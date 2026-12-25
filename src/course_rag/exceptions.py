"""Domain exceptions used across the application."""


class CourseRAGError(Exception):
    """Base exception for expected application failures."""


class ConfigurationError(CourseRAGError):
    """Raised when application configuration is invalid."""


class UnsupportedDocumentError(CourseRAGError):
    """Raised when a document type is unsupported."""


class ScannedPdfError(UnsupportedDocumentError):
    """Raised when a PDF contains no extractable text."""


class DocumentDecodeError(CourseRAGError):
    """Raised when a text file cannot be decoded."""


class IndexNotFoundError(CourseRAGError):
    """Raised when no compatible local index exists."""


class IndexConfigurationMismatchError(CourseRAGError):
    """Raised when an index was built with incompatible settings."""


class IndexCorruptedError(CourseRAGError):
    """Raised when a persisted vector index cannot be read safely."""


class QwenUnavailableError(CourseRAGError):
    """Raised when Alibaba Cloud Model Studio cannot serve a Qwen request."""


class EvaluationDatasetError(CourseRAGError):
    """Raised when an evaluation dataset is invalid."""
