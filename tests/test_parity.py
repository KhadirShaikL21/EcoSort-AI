import io
import pytest

def test_local_api_parity(client, classifier, validation_image):
    # Local integration check only; not independent notebook parity.
    direct = classifier.predict_file(validation_image)
    response = client.post('/api/predict', data={'image': (io.BytesIO(validation_image.read_bytes()), validation_image.name)}, content_type='multipart/form-data')
    assert response.status_code == 200
    api = response.get_json()
    assert api['prediction'] == direct['prediction']
    assert api['probabilities'] == pytest.approx(direct['probabilities'], abs=1e-6)
