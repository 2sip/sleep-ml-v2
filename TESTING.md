# Testing Strategy

## Unit Tests
- Testing individual preprocessing functions (filters, normalization).
- Testing feature extraction logic.
- Testing data loader.

## Integration Tests
- End-to-end preprocessing of a sample EDF file.
- Training loop on a small subset of data.

## Running Tests
`pytest tests/`
