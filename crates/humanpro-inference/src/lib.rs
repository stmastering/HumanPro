//! Stable contracts for the legacy portrait models.
//!
//! This crate deliberately does not implement inference yet. Runtime adapters must
//! preserve each model's input/output contract before the UI enables AI retouch.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelId {
    FaceLandmarker,
    FaceParsingBisenet,
    AbpnSmoothing,
    AbpnBlemish,
    PersonSegmentation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeFamily {
    MediaPipeTasks,
    Onnx,
    LiteRt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorLayout {
    Nhwc,
    Nchw,
    LandmarkTask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// A zero in a declared shape is a wildcard for a runtime-determined dimension.
pub struct ModelContract {
    pub id: ModelId,
    pub asset_name: &'static str,
    pub sha256: &'static str,
    pub runtime: RuntimeFamily,
    pub input_layout: TensorLayout,
    pub input_shape: &'static [usize],
    pub output_layout: TensorLayout,
    pub output_shape: &'static [usize],
}

pub const MODEL_CONTRACTS: &[ModelContract] = &[
    ModelContract {
        id: ModelId::FaceLandmarker,
        asset_name: "face_landmarker.task",
        sha256: "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        runtime: RuntimeFamily::MediaPipeTasks,
        input_layout: TensorLayout::LandmarkTask,
        input_shape: &[],
        output_layout: TensorLayout::LandmarkTask,
        output_shape: &[],
    },
    ModelContract {
        id: ModelId::FaceParsingBisenet,
        asset_name: "resnet18_v2.onnx",
        sha256: "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16",
        runtime: RuntimeFamily::Onnx,
        input_layout: TensorLayout::Nchw,
        input_shape: &[1, 3, 512, 512],
        output_layout: TensorLayout::Nchw,
        // Spatial dimensions are dynamic in the ONNX graph output.
        output_shape: &[1, 19, 0, 0],
    },
    ModelContract {
        id: ModelId::AbpnSmoothing,
        asset_name: "skin-smooth-512-gpu.tflite",
        sha256: "c50b14b594f5136bccbf35ff11ea20c075f681ad4d088ecbc24466cdab52b043",
        runtime: RuntimeFamily::LiteRt,
        input_layout: TensorLayout::Nhwc,
        input_shape: &[1, 512, 512, 3],
        output_layout: TensorLayout::Nhwc,
        output_shape: &[1, 512, 512, 3],
    },
    ModelContract {
        id: ModelId::AbpnBlemish,
        asset_name: "skin-blemish-768-gpu.tflite",
        sha256: "8dce541ec9c75fec40e85433832b4c781b9b7d7f23dfcbc93635bd222fdccfc5",
        runtime: RuntimeFamily::LiteRt,
        input_layout: TensorLayout::Nhwc,
        input_shape: &[1, 768, 768, 3],
        output_layout: TensorLayout::Nhwc,
        output_shape: &[1, 768, 768, 1],
    },
    ModelContract {
        id: ModelId::PersonSegmentation,
        asset_name: "selfie_segmenter.tflite",
        sha256: "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b",
        runtime: RuntimeFamily::LiteRt,
        input_layout: TensorLayout::Nhwc,
        input_shape: &[],
        output_layout: TensorLayout::Nhwc,
        output_shape: &[],
    },
];

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    values: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    EmptyShape,
    ZeroDimension,
    ElementCount { expected: usize, actual: usize },
}

impl fmt::Display for TensorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape => write!(formatter, "tensor shape cannot be empty"),
            Self::ZeroDimension => write!(formatter, "tensor dimensions must be non-zero"),
            Self::ElementCount { expected, actual } => {
                write!(formatter, "tensor requires {expected} values, got {actual}")
            }
        }
    }
}

impl std::error::Error for TensorError {}

impl Tensor {
    pub fn new(shape: Vec<usize>, values: Vec<f32>) -> Result<Self, TensorError> {
        if shape.is_empty() {
            return Err(TensorError::EmptyShape);
        }
        if shape.contains(&0) {
            return Err(TensorError::ZeroDimension);
        }
        let expected = shape
            .iter()
            .try_fold(1_usize, |count, dim| count.checked_mul(*dim))
            .ok_or(TensorError::ZeroDimension)?;
        if values.len() != expected {
            return Err(TensorError::ElementCount {
                expected,
                actual: values.len(),
            });
        }
        Ok(Self { shape, values })
    }

    pub fn matches_shape(&self, expected: &[usize]) -> bool {
        self.shape.len() == expected.len()
            && self
                .shape
                .iter()
                .zip(expected)
                .all(|(actual, wanted)| *wanted == 0 || actual == wanted)
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// Adapter boundary for ONNX Runtime and LiteRT implementations.
pub trait TensorRuntime {
    type Error;

    fn infer(&mut self, model: ModelId, input: &Tensor) -> Result<Tensor, Self::Error>;
}

pub fn contract_for(id: ModelId) -> &'static ModelContract {
    MODEL_CONTRACTS
        .iter()
        .find(|contract| contract.id == id)
        .expect("every supported model has a declared contract")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_control_branch_models_are_registered_once() {
        assert_eq!(MODEL_CONTRACTS.len(), 5);
        for (index, contract) in MODEL_CONTRACTS.iter().enumerate() {
            assert!(!MODEL_CONTRACTS[index + 1..]
                .iter()
                .any(|other| other.id == contract.id));
            assert_eq!(contract.sha256.len(), 64);
        }
    }

    #[test]
    fn onnx_and_litert_tensor_shapes_match_the_control_branch() {
        assert_eq!(
            contract_for(ModelId::FaceParsingBisenet).input_shape,
            [1, 3, 512, 512]
        );
        assert_eq!(
            contract_for(ModelId::FaceParsingBisenet).output_shape,
            [1, 19, 0, 0]
        );
        assert_eq!(
            contract_for(ModelId::AbpnSmoothing).input_shape,
            [1, 512, 512, 3]
        );
        assert_eq!(
            contract_for(ModelId::AbpnBlemish).output_shape,
            [1, 768, 768, 1]
        );
    }

    #[test]
    fn tensor_rejects_mismatched_value_count() {
        assert_eq!(
            Tensor::new(vec![1, 3, 2, 2], vec![0.0; 11]),
            Err(TensorError::ElementCount {
                expected: 12,
                actual: 11
            })
        );
    }

    #[test]
    fn tensor_accepts_valid_shape() {
        let tensor = Tensor::new(vec![1, 2, 2], vec![0.0; 4]).unwrap();
        assert_eq!(tensor.shape(), [1, 2, 2]);
        assert_eq!(tensor.values().len(), 4);
        assert!(tensor.matches_shape(&[1, 2, 0]));
        assert!(!tensor.matches_shape(&[1, 3, 0]));
    }
}
