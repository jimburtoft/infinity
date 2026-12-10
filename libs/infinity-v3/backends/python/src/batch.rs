use crate::envelope::OutputSnapshot;
use infinity_v3_backend_core::{
    result_memory, BackendError, Batch, DecisionInput, DecisionOutput, Embedding, Embeddings,
    MultimodalEncoding, Predictions, SharedF32,
};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

/// Rectangular input derived from the packed core batch. Accelerator plugins may
/// compile per shape, so one padded width is preferable to ragged rows.
#[derive(Debug, Clone)]
pub(crate) struct PaddedInputs {
    pub batch_size: usize,
    pub seq_len: usize,
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    pub token_type_ids: Vec<i64>,
    pub position_ids: Vec<i64>,
    pub lengths: Vec<i64>,
    pub pooled_indices: Vec<i64>,
    pub raw_indices: Vec<i64>,
    /// Typed decisions only: per-sequence question type, marker offsets (`batch_size + 1`
    /// entries into `markers`), and sequence-relative marker positions. Empty otherwise.
    pub question_types: Vec<i64>,
    pub marker_offsets: Vec<i64>,
    pub markers: Vec<i64>,
    /// Block decisions only (`layout == "flat"`): `input_ids` holds the packed ids and
    /// `cumulative_seq_lengths` their offsets; the padded arrays are empty. `prefix_lengths`
    /// gives each sequence's shared state length, and `markers` its readout rows `0..k`.
    pub flat: bool,
    pub cumulative_seq_lengths: Vec<i64>,
    pub prefix_lengths: Vec<i64>,
    pub images: ImageTables,
}

/// Images of a block-decision batch, each distinct patch set once. `refs` holds
/// `(sequence, first placeholder, image)` triples; image `i` has grid `grids[2i..2i+2]`
/// (patch rows, columns) and patches `pixels[pixel_offsets[i]..pixel_offsets[i + 1]]`
/// (HWC 16 x 16 x 3 per patch, float32 in [0, 1]).
#[derive(Debug, Clone, Default)]
pub(crate) struct ImageTables {
    pub refs: Vec<i64>,
    pub grids: Vec<i64>,
    pub pixel_offsets: Vec<i64>,
    pub pixels: Vec<f32>,
}

impl ImageTables {
    pub(crate) fn from_batch(
        multimodal: &[Option<Arc<MultimodalEncoding>>],
    ) -> Result<Self, BackendError> {
        let mut tables = Self::default();
        let mut seen: Vec<usize> = Vec::new();
        for (sequence, media) in multimodal.iter().enumerate() {
            let Some(media) = media else { continue };
            if !media.audios.is_empty() {
                return Err(BackendError::Inference(
                    "Python backend decisions do not take audio".into(),
                ));
            }
            for (start, patches) in &media.images {
                let key = Arc::as_ptr(patches) as usize;
                let index = match seen.iter().position(|&k| k == key) {
                    Some(index) => index,
                    None => {
                        if tables.pixel_offsets.is_empty() {
                            tables.pixel_offsets.push(0);
                        }
                        let [t, h, w] = patches.grid_thw;
                        tables.grids.extend([(t * h) as i64, w as i64]);
                        tables
                            .pixels
                            .try_reserve(patches.pixels.len())
                            .map_err(|e| BackendError::Overloaded(e.to_string()))?;
                        tables.pixels.extend_from_slice(&patches.pixels);
                        tables.pixel_offsets.push(tables.pixels.len() as i64);
                        seen.push(key);
                        seen.len() - 1
                    }
                };
                tables
                    .refs
                    .extend([sequence as i64, *start as i64, index as i64]);
            }
        }
        Ok(tables)
    }
}

/// Keeps the Rust input buffers alive while queued numpy views reference them.
#[pyclass]
struct PaddedInputOwner {
    _inputs: Arc<PaddedInputs>,
}

impl PaddedInputs {
    pub(crate) fn to_python<'py>(
        self: &Arc<Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let owner = Bound::new(
            py,
            PaddedInputOwner {
                _inputs: self.clone(),
            },
        )?
        .into_any();
        let payload = PyDict::new(py);
        payload.set_item("batch_size", self.batch_size)?;
        payload.set_item("seq_len", self.seq_len)?;
        payload.set_item("layout", if self.flat { "flat" } else { "padded" })?;
        for (name, values) in [
            ("input_ids", &self.input_ids),
            ("attention_mask", &self.attention_mask),
            ("token_type_ids", &self.token_type_ids),
            ("position_ids", &self.position_ids),
            ("lengths", &self.lengths),
            ("pooled_indices", &self.pooled_indices),
            ("raw_indices", &self.raw_indices),
            ("question_types", &self.question_types),
            ("marker_offsets", &self.marker_offsets),
            ("markers", &self.markers),
            ("cumulative_seq_lengths", &self.cumulative_seq_lengths),
            ("prefix_lengths", &self.prefix_lengths),
            ("image_refs", &self.images.refs),
            ("image_grids", &self.images.grids),
            ("image_pixel_offsets", &self.images.pixel_offsets),
        ] {
            // SAFETY: the NumPy base owns the immutable Rust buffers.
            let view = unsafe {
                PyArray1::borrow_from_array(
                    &numpy::ndarray::ArrayView1::from(values.as_slice()),
                    owner.clone(),
                )
            };
            payload.set_item(name, view)?;
        }
        // SAFETY: as above.
        let pixels = unsafe {
            PyArray1::borrow_from_array(
                &numpy::ndarray::ArrayView1::from(self.images.pixels.as_slice()),
                owner.clone(),
            )
        };
        payload.set_item("image_pixels", pixels)?;
        Ok(payload)
    }

    fn raw_row_count(&self) -> Result<usize, BackendError> {
        self.raw_indices.iter().try_fold(0usize, |total, &index| {
            let index = usize::try_from(index)
                .map_err(|_| BackendError::Inference("raw index is negative".into()))?;
            let length = self
                .lengths
                .get(index)
                .copied()
                .ok_or_else(|| BackendError::Inference("raw index is out of range".into()))?;
            let length = usize::try_from(length)
                .map_err(|_| BackendError::Inference("sequence length is negative".into()))?;
            total
                .checked_add(length)
                .ok_or_else(|| BackendError::Inference("raw output row count overflow".into()))
        })
    }
}

fn validate_text_layout(batch: &Batch) -> Result<(), BackendError> {
    if batch.multimodal.iter().any(Option::is_some) {
        return Err(BackendError::Inference(
            "Python backend does not support multimodal inputs".into(),
        ));
    }
    if batch.compact_input_ids.is_some()
        || batch.compact_position_ids.is_some()
        || batch.fold_gather.is_some()
        || batch.scatter_unfold.is_some()
    {
        return Err(BackendError::Inference(
            "Python backend does not support folded/compact token layouts".into(),
        ));
    }
    Ok(())
}

/// Text inputs may borrow the local Batch or the aligned request loan.
pub(crate) struct PackedInputs<'a> {
    pub input_ids: &'a [u32],
    pub token_type_ids: &'a [u32],
    pub position_ids: &'a [u32],
    pub cumulative_seq_lengths: &'a [u32],
    pub pooled_indices: &'a [u32],
    pub raw_indices: &'a [u32],
}

impl<'a> TryFrom<&'a Batch> for PackedInputs<'a> {
    type Error = BackendError;

    fn try_from(batch: &'a Batch) -> Result<Self, Self::Error> {
        validate_text_layout(batch)?;
        Ok(Self {
            input_ids: &batch.input_ids,
            token_type_ids: &batch.token_type_ids,
            position_ids: &batch.position_ids,
            cumulative_seq_lengths: &batch.cumulative_seq_lengths,
            pooled_indices: &batch.pooled_indices,
            raw_indices: &batch.raw_indices,
        })
    }
}

impl<'a> PackedInputs<'a> {
    /// A decision batch's text arrays; its images travel separately (`ImageTables`).
    pub(crate) fn decision(batch: &'a Batch) -> Result<Self, BackendError> {
        if batch.compact_input_ids.is_some()
            || batch.compact_position_ids.is_some()
            || batch.fold_gather.is_some()
            || batch.scatter_unfold.is_some()
        {
            return Err(BackendError::Inference(
                "Python backend does not support folded/compact token layouts".into(),
            ));
        }
        Ok(Self {
            input_ids: &batch.input_ids,
            token_type_ids: &batch.token_type_ids,
            position_ids: &batch.position_ids,
            cumulative_seq_lengths: &batch.cumulative_seq_lengths,
            pooled_indices: &batch.pooled_indices,
            raw_indices: &batch.raw_indices,
        })
    }
}

pub(crate) fn pad_batch(batch: &Batch) -> Result<PaddedInputs, BackendError> {
    PackedInputs::try_from(batch)?.pad()
}

impl PackedInputs<'_> {
    /// The packed ids without padding: one row per sequence by `cumulative_seq_lengths`.
    pub(crate) fn flat(self) -> Result<PaddedInputs, BackendError> {
        let invalid = |message: &str| BackendError::Inference(message.into());
        let offsets = self.cumulative_seq_lengths;
        if offsets.len() < 2
            || offsets.first() != Some(&0)
            || offsets.last().map(|&v| v as usize) != Some(self.input_ids.len())
            || offsets.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(invalid(
                "Python backend batch cumulative lengths are invalid",
            ));
        }
        let lengths: Vec<i64> = offsets.windows(2).map(|w| i64::from(w[1] - w[0])).collect();
        Ok(PaddedInputs {
            batch_size: offsets.len() - 1,
            seq_len: lengths.iter().copied().max().unwrap_or_default() as usize,
            input_ids: self.input_ids.iter().copied().map(i64::from).collect(),
            attention_mask: Vec::new(),
            token_type_ids: Vec::new(),
            position_ids: Vec::new(),
            lengths,
            pooled_indices: Vec::new(),
            raw_indices: Vec::new(),
            question_types: Vec::new(),
            marker_offsets: Vec::new(),
            markers: Vec::new(),
            flat: true,
            cumulative_seq_lengths: offsets.iter().copied().map(i64::from).collect(),
            prefix_lengths: Vec::new(),
            images: ImageTables::default(),
        })
    }

    pub(crate) fn pad(self) -> Result<PaddedInputs, BackendError> {
        let Self {
            input_ids,
            token_type_ids,
            position_ids,
            cumulative_seq_lengths: offsets,
            pooled_indices,
            raw_indices,
        } = self;
        let invalid = |message: &str| BackendError::Inference(message.into());
        if offsets.len() < 2 || offsets.first() != Some(&0) {
            return Err(invalid(
                "Python backend requires sequences with offsets starting at zero",
            ));
        }
        let tokens = input_ids.len();
        if token_type_ids.len() != tokens || position_ids.len() != tokens {
            return Err(invalid("Python backend batch tensor lengths disagree"));
        }
        let batch_size = offsets.len() - 1;
        let lengths = offsets
            .windows(2)
            .map(|range| {
                range[1]
                    .checked_sub(range[0])
                    .filter(|_| range[1] as usize <= tokens)
                    .map(i64::from)
                    .ok_or_else(|| invalid("Python backend batch cumulative lengths are invalid"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let seq_len = lengths.iter().copied().max().unwrap_or_default() as usize;
        if seq_len == 0 {
            return Err(invalid("Python backend batch contains an empty sequence"));
        }
        if pooled_indices
            .iter()
            .chain(raw_indices)
            .any(|&index| index as usize >= batch_size)
        {
            return Err(invalid("Python backend output index is out of range"));
        }
        let total = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| invalid("Python backend padded batch size overflow"))?;
        let [mut ids, mut types, mut positions, mut attention_mask] =
            [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for values in [&mut ids, &mut types, &mut positions, &mut attention_mask] {
            values
                .try_reserve_exact(total)
                .map_err(|error| BackendError::Overloaded(error.to_string()))?;
        }
        for range in offsets.windows(2) {
            let start = range[0] as usize;
            let end = range[1] as usize;
            let row_start = attention_mask.len();
            let row_end = row_start + seq_len;
            // Offsets and all three source lengths were validated above.
            for (src, dst) in [
                (input_ids, &mut ids),
                (token_type_ids, &mut types),
                (position_ids, &mut positions),
            ] {
                dst.extend(src[start..end].iter().copied().map(i64::from));
                dst.resize(row_end, 0);
            }
            attention_mask.resize(row_start + (end - start), 1);
            attention_mask.resize(row_end, 0);
        }
        Ok(PaddedInputs {
            batch_size,
            seq_len,
            input_ids: ids,
            attention_mask,
            token_type_ids: types,
            position_ids: positions,
            lengths,
            pooled_indices: pooled_indices.iter().copied().map(i64::from).collect(),
            raw_indices: raw_indices.iter().copied().map(i64::from).collect(),
            question_types: Vec::new(),
            marker_offsets: Vec::new(),
            markers: Vec::new(),
            flat: false,
            cumulative_seq_lengths: Vec::new(),
            prefix_lengths: Vec::new(),
            images: ImageTables::default(),
        })
    }
}

/// Flattened Laya decision metadata in sequence order. `Warmup` entries become a
/// question type of 0 with no markers; the plugin returns no logits for them.
pub(crate) struct DecisionArrays {
    pub question_types: Vec<i64>,
    pub marker_offsets: Vec<i64>,
    pub markers: Vec<i64>,
    /// Non-empty exactly for block decisions (one entry per sequence).
    pub prefix_lengths: Vec<i64>,
}

impl DecisionArrays {
    pub(crate) fn is_block(&self) -> bool {
        !self.prefix_lengths.is_empty()
    }
}

pub(crate) fn decision_arrays(
    inputs: &[DecisionInput],
    batch_size: usize,
) -> Result<DecisionArrays, BackendError> {
    let invalid = |message: &str| BackendError::Inference(message.into());
    if inputs.len() != batch_size {
        return Err(invalid(
            "Python backend decision inputs do not match the batch",
        ));
    }
    let mut question_types = Vec::with_capacity(batch_size);
    let mut marker_offsets = Vec::with_capacity(batch_size + 1);
    let mut markers = Vec::new();
    let mut prefix_lengths = Vec::new();
    marker_offsets.push(0);
    let block = inputs
        .iter()
        .any(|input| matches!(input, DecisionInput::BlockOptionTokens { .. }));
    for input in inputs {
        match input {
            DecisionInput::BlockOptionTokens {
                token_ids,
                prefix_length,
                ..
            } => {
                question_types.push(0);
                prefix_lengths
                    .push(i64::try_from(*prefix_length).map_err(|_| invalid("prefix overflow"))?);
                markers.extend(token_ids.iter().map(|&t| i64::from(t)));
            }
            DecisionInput::Laya { .. } if block => {
                return Err(invalid(
                    "Python backend cannot mix Laya and block decisions in one batch",
                ))
            }
            DecisionInput::Laya {
                question_type,
                markers: sequence_markers,
            } => {
                question_types.push(
                    i64::try_from(*question_type).map_err(|_| invalid("question type overflow"))?,
                );
                for &marker in sequence_markers {
                    markers.push(i64::try_from(marker).map_err(|_| invalid("marker overflow"))?);
                }
            }
            DecisionInput::Warmup => {
                question_types.push(0);
                if block {
                    prefix_lengths.push(0);
                }
            }
            _ => {
                return Err(invalid(
                    "Python backend supports Laya and block option-token decisions",
                ))
            }
        }
        marker_offsets.push(i64::try_from(markers.len()).map_err(|_| invalid("marker overflow"))?);
    }
    Ok(DecisionArrays {
        question_types,
        marker_offsets,
        markers,
        prefix_lengths,
    })
}

impl PaddedInputs {
    pub(crate) fn with_decisions(mut self, decisions: DecisionArrays) -> Self {
        self.question_types = decisions.question_types;
        self.marker_offsets = decisions.marker_offsets;
        self.markers = decisions.markers;
        self.prefix_lengths = decisions.prefix_lengths;
        self
    }

    pub(crate) fn with_images(mut self, images: ImageTables) -> Self {
        self.images = images;
        self
    }
}

/// Decision results: one row per sequence, `[logit_0 .. logit_{k-1}, (padding), action_probability]`
/// with width `max_k + 1`. The marker offsets give each sequence's option count `k`.
pub(crate) fn pack_decisions(
    output: OutputSnapshot,
    inputs: &PaddedInputs,
    pool: &Arc<result_memory::ResultPool>,
) -> Result<Vec<DecisionOutput>, BackendError> {
    let OutputSnapshot {
        values,
        rows,
        width,
        memory: _snapshot,
    } = output;
    let invalid = |message: String| BackendError::Inference(message);
    if rows != inputs.batch_size {
        return Err(invalid(format!(
            "Python backend returned {rows} decision rows; expected {}",
            inputs.batch_size
        )));
    }
    let mut result = Vec::new();
    result
        .try_reserve_exact(rows)
        .map_err(|error| BackendError::Overloaded(error.to_string()))?;
    if width == 0 || inputs.marker_offsets.len() != rows + 1 {
        return Err(invalid(format!(
            "Python backend decision output width {width} or marker offsets {} do not match {rows} rows",
            inputs.marker_offsets.len()
        )));
    }
    for (index, bounds) in inputs.marker_offsets.windows(2).enumerate() {
        let (Ok(start), Ok(end)) = (usize::try_from(bounds[0]), usize::try_from(bounds[1])) else {
            return Err(invalid(format!(
                "negative marker offset in decision row {index}"
            )));
        };
        let Some(count) = end.checked_sub(start).filter(|count| *count < width) else {
            return Err(invalid(format!(
                "Python backend decision row {index} has width {width}; markers {start}..{end} do not fit"
            )));
        };
        let Some(row) = values.get(index * width..(index + 1) * width) else {
            return Err(invalid(format!(
                "Python backend decision output is missing row {index}"
            )));
        };
        let (Some(head), Some(&action_probability)) = (row.get(..count), row.last()) else {
            return Err(invalid(format!(
                "Python backend decision row {index} is malformed"
            )));
        };
        let bytes = count * std::mem::size_of::<f32>();
        let memory = pool.reserve(bytes)?;
        let mut logits = Vec::new();
        logits
            .try_reserve_exact(count)
            .map_err(|error| BackendError::Overloaded(error.to_string()))?;
        logits.extend_from_slice(head);
        result.push(DecisionOutput {
            logits,
            action_probability,
            memory: Some(memory),
        });
    }
    Ok(result)
}

/// Private, immutable Rust allocation backing shared float rows.
struct FloatOwner(Vec<f32>);

impl AsRef<[u8]> for FloatOwner {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: f32 values are initialized and the private owner never mutates
        // or resizes the allocation after it is handed to Bytes.
        unsafe {
            std::slice::from_raw_parts(
                self.0.as_ptr().cast::<u8>(),
                std::mem::size_of_val(self.0.as_slice()),
            )
        }
    }
}

pub(crate) fn pack_embeddings(
    output: OutputSnapshot,
    inputs: &PaddedInputs,
) -> Result<Embeddings, BackendError> {
    let OutputSnapshot {
        values,
        rows,
        width,
        memory,
    } = output;
    let expected = inputs
        .pooled_indices
        .len()
        .checked_add(inputs.raw_row_count()?)
        .ok_or_else(|| {
            BackendError::Inference("Python backend output row count overflow".into())
        })?;
    if rows != expected {
        return Err(BackendError::Inference(format!(
            "Python backend returned {rows} rows; expected {expected}"
        )));
    }
    let bytes = bytes::Bytes::from_owner(FloatOwner(values));
    let element_size = std::mem::size_of::<f32>();
    let mut result = Embeddings::default();
    result
        .try_reserve(inputs.pooled_indices.len() + inputs.raw_indices.len())
        .map_err(|error| BackendError::Overloaded(error.to_string()))?;
    let mut row = 0usize;
    for &index in &inputs.pooled_indices {
        let offset = row
            .checked_mul(width)
            .and_then(|value| value.checked_mul(element_size))
            .ok_or_else(|| BackendError::Inference("Python backend row offset overflow".into()))?;
        let shared = SharedF32::shared(bytes.clone(), offset, width)
            .map_err(|error| BackendError::Inference(format!("Python backend {error}")))?;
        let index = usize::try_from(index)
            .map_err(|_| BackendError::Inference("pooled index is negative".into()))?;
        result.insert(index, Embedding::Shared(shared));
        row += 1;
    }
    for &index in &inputs.raw_indices {
        let index = usize::try_from(index)
            .map_err(|_| BackendError::Inference("raw index is negative".into()))?;
        let length = *inputs
            .lengths
            .get(index)
            .ok_or_else(|| BackendError::Inference("raw index is out of range".into()))?
            as usize;
        let mut token_rows = Vec::new();
        token_rows
            .try_reserve_exact(length)
            .map_err(|error| BackendError::Overloaded(error.to_string()))?;
        for _ in 0..length {
            let offset = row
                .checked_mul(width)
                .and_then(|value| value.checked_mul(element_size))
                .ok_or_else(|| {
                    BackendError::Inference("Python backend row offset overflow".into())
                })?;
            token_rows.push(
                SharedF32::shared(bytes.clone(), offset, width)
                    .map_err(|error| BackendError::Inference(format!("Python backend {error}")))?,
            );
            row += 1;
        }
        result.insert(index, Embedding::SharedAll(token_rows));
    }
    result.memory = Some(memory);
    Ok(result)
}

pub(crate) fn pack_predictions(
    output: OutputSnapshot,
    inputs: &PaddedInputs,
    pool: &Arc<result_memory::ResultPool>,
) -> Result<Predictions, BackendError> {
    let OutputSnapshot {
        values,
        rows,
        width,
        memory: snapshot_memory,
    } = output;
    if rows != inputs.batch_size {
        return Err(BackendError::Inference(format!(
            "Python backend returned {rows} prediction rows; expected {}",
            inputs.batch_size
        )));
    }
    let bytes = values
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| BackendError::Inference("Python backend result size overflow".into()))?;
    // The snapshot remains live while score rows are copied. Admit that overlap
    // before allocating; transfer only the new reservation to the result.
    let memory = pool.reserve(bytes)?;
    let mut result = Predictions::default();
    result
        .try_reserve(inputs.batch_size)
        .map_err(|error| BackendError::Overloaded(error.to_string()))?;
    for index in 0..inputs.batch_size {
        let start = index.checked_mul(width).ok_or_else(|| {
            BackendError::Inference("Python backend prediction offset overflow".into())
        })?;
        let end = start.checked_add(width).ok_or_else(|| {
            BackendError::Inference("Python backend prediction offset overflow".into())
        })?;
        let row_values = values.get(start..end).ok_or_else(|| {
            BackendError::Inference("Python backend prediction row is missing".into())
        })?;
        let mut scores = Vec::new();
        scores
            .try_reserve_exact(width)
            .map_err(|error| BackendError::Overloaded(error.to_string()))?;
        scores.extend_from_slice(row_values);
        result.insert(index, scores);
    }
    drop(values);
    drop(snapshot_memory);
    result.memory = Some(memory);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::PyArrayMethods;

    fn batch() -> Batch {
        Batch {
            multimodal: vec![],
            input_ids: vec![10, 11, 20, 21, 22],
            token_type_ids: vec![0, 0, 1, 1, 1],
            position_ids: vec![0, 1, 0, 1, 2],
            cumulative_seq_lengths: vec![0, 2, 5],
            max_length: 3,
            pooled_indices: vec![0],
            raw_indices: vec![1],
            compact_input_ids: None,
            compact_position_ids: None,
            fold_gather: None,
            scatter_unfold: None,
            tokens: vec![],
            offsets: vec![],
        }
    }

    #[test]
    fn pads_ragged_batches_and_builds_masks() {
        let padded = pad_batch(&batch()).unwrap();
        assert_eq!((padded.batch_size, padded.seq_len), (2, 3));
        assert_eq!(padded.input_ids, vec![10, 11, 0, 20, 21, 22]);
        assert_eq!(padded.attention_mask, vec![1, 1, 0, 1, 1, 1]);
        assert_eq!(padded.token_type_ids, vec![0, 0, 0, 1, 1, 1]);
        assert_eq!(padded.position_ids, vec![0, 1, 0, 0, 1, 2]);
        assert_eq!(padded.lengths, vec![2, 3]);
        assert_eq!(padded.pooled_indices, vec![0]);
        assert_eq!(padded.raw_indices, vec![1]);
    }

    #[test]
    fn rejects_inconsistent_cumulative_lengths() {
        let mut batch = batch();
        batch.cumulative_seq_lengths = vec![0, 2, 9];
        assert!(pad_batch(&batch).is_err());
    }

    #[test]
    fn input_arrays_borrow_rust_buffers_without_copying() {
        Python::initialize();
        let inputs = Arc::new(pad_batch(&batch()).unwrap());
        let input_ptr = inputs.input_ids.as_ptr();
        Python::attach(|py| {
            let payload = inputs.to_python(py).unwrap();
            let array = payload
                .get_item("input_ids")
                .unwrap()
                .unwrap()
                .extract::<Bound<'_, PyArray1<i64>>>()
                .unwrap();
            assert_eq!(array.readonly().as_slice().unwrap().as_ptr(), input_ptr);
        });
    }

    #[test]
    fn packs_pooled_and_raw_rows_in_request_order() {
        let padded = pad_batch(&batch()).unwrap();
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let output = OutputSnapshot {
            memory: result_memory::global_pool()
                .unwrap()
                .reserve(values.len() * 4)
                .unwrap(),
            values,
            rows: 4,
            width: 2,
        };
        let embeddings = pack_embeddings(output, &padded).unwrap();
        let Embedding::Shared(pooled) = &embeddings[&0] else {
            panic!("expected pooled output");
        };
        assert_eq!(pooled.as_ref(), &[1.0, 2.0]);
        let Embedding::SharedAll(raw) = &embeddings[&1] else {
            panic!("expected raw output");
        };
        assert_eq!(raw.len(), 3);
        assert_eq!(raw[0].as_ref(), &[3.0, 4.0]);
        assert_eq!(raw[1].as_ref(), &[5.0, 6.0]);
        assert_eq!(raw[2].as_ref(), &[7.0, 8.0]);
    }
    fn prediction_snapshot(pool: &Arc<result_memory::ResultPool>) -> OutputSnapshot {
        OutputSnapshot {
            values: vec![1.0, 2.0, 3.0, 4.0],
            rows: 2,
            width: 2,
            memory: pool.reserve(16).unwrap(),
        }
    }

    #[test]
    fn predictions_reject_unfunded_copy_and_release_the_snapshot() {
        let pool = result_memory::ResultPool::new(16).unwrap();
        let output = prediction_snapshot(&pool);
        let result = pack_predictions(output, &pad_batch(&batch()).unwrap(), &pool);
        assert!(matches!(result, Err(BackendError::Overloaded(_))));
        assert_eq!(pool.used(), 0);
    }

    #[test]
    fn predictions_transfer_the_reservation_after_copying() {
        let pool = result_memory::ResultPool::new(32).unwrap();
        let output = prediction_snapshot(&pool);
        let result = pack_predictions(output, &pad_batch(&batch()).unwrap(), &pool).unwrap();
        assert_eq!(result[&0], [1.0, 2.0]);
        assert_eq!(result[&1], [3.0, 4.0]);
        assert_eq!(pool.used(), 16);
        drop(result);
        assert_eq!(pool.used(), 0);
    }
}
