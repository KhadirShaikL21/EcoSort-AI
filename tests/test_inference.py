import math
import pytest
import torch
from inference import WasteClassifier, InvalidImageError, MAX_FILE_BYTES
from conftest import CLASSES, image_bytes

def test_model_configuration(classifier):
    assert classifier.classes == CLASSES
    assert classifier.threshold == 0.7
    assert classifier.device.type == 'cpu'
    assert not classifier.model.training
    assert classifier.model.fc.out_features == 6

@pytest.mark.parametrize('fmt,mode', [('JPEG','RGB'),('PNG','RGBA'),('WEBP','RGB'),('PNG','L')])
def test_decode_and_preprocess(classifier, fmt, mode):
    image = classifier.decode_image(image_bytes(fmt, mode))
    assert image.mode == 'RGB'
    tensor = classifier.preprocess(image)
    assert tensor.shape == (3,224,224)
    assert torch.isfinite(tensor).all()

@pytest.mark.parametrize('payload', [b'', b'not an image', image_bytes('BMP')], ids=['empty','corrupt','unsupported'])
def test_invalid_image(payload):
    with pytest.raises(InvalidImageError):
        WasteClassifier.decode_image(payload)

def test_oversized_image():
    with pytest.raises(InvalidImageError):
        WasteClassifier.decode_image(b'x' * (MAX_FILE_BYTES + 1))

def test_known_validation_prediction(classifier, validation_image):
    result = classifier.predict_file(validation_image)
    p = result['probabilities']
    assert set(p) == set(CLASSES)
    assert all(math.isfinite(v) and 0 <= v <= 1 for v in p.values())
    assert sum(p.values()) == pytest.approx(1, abs=1e-6)
    assert result['prediction'] == max(p, key=p.get) == 'cardboard'
    assert result['confidence'] == pytest.approx(p[result['prediction']])
    assert result['confidence'] == pytest.approx(0.997256338596344, abs=1e-4)
    assert result['low_confidence'] is False
    assert 0 <= result['inference_ms'] <= result['processing_ms']

def test_repeatability(classifier, validation_image):
    a = classifier.predict_file(validation_image)
    b = classifier.predict_file(validation_image)
    assert a['probabilities'] == pytest.approx(b['probabilities'], abs=1e-6)

@pytest.mark.parametrize('logits,expected', [([0.]*6,True),([10.,0.,0.,0.,0.,0.],False)])
def test_confidence_branch(classifier, monkeypatch, logits, expected):
    # Controlled logits test decision logic, not trained model accuracy.
    monkeypatch.setattr(classifier.model, 'forward', lambda x: torch.tensor([logits]))
    result = classifier.predict_bytes(image_bytes())
    assert result['low_confidence'] is expected
    assert (result['confidence'] < 0.7) is expected
