import io
import pytest
from inference import MAX_FILE_BYTES
from conftest import CLASSES, image_bytes

def upload(client, payload, filename='image.jpg'):
    return client.post('/api/predict', data={'image': (io.BytesIO(payload), filename)}, content_type='multipart/form-data')

def test_homepage(client):
    response = client.get('/')
    assert response.status_code == 200
    assert b'EcoSort' in response.data
    assert response.headers['X-Content-Type-Options'] == 'nosniff'
    assert response.headers['X-Frame-Options'] == 'DENY'
    assert 'Content-Security-Policy' in response.headers

def test_health(client):
    response = client.get('/api/health')
    assert response.status_code == 200
    data = response.get_json()
    assert data['status'] == 'ready'
    assert data['classes'] == CLASSES
    assert data['device'] == 'cpu'
    assert data['threshold'] == 0.7

def test_valid_upload(client, validation_image):
    response = upload(client, validation_image.read_bytes(), validation_image.name)
    assert response.status_code == 200
    data = response.get_json()
    assert data['success'] is True
    assert data['prediction'] == 'cardboard'
    assert sum(data['probabilities'].values()) == pytest.approx(1, abs=1e-6)

@pytest.mark.parametrize('payload,name', [(b'', 'empty.jpg'),(b'broken','bad.jpg'),(image_bytes('BMP'),'bad.bmp'),(b'x','')], ids=['empty','corrupt','unsupported','no-filename'])
def test_invalid_upload(client,payload,name):
    response = upload(client,payload,name)
    assert response.status_code == 400
    assert response.get_json()['success'] is False
    assert response.get_json()['error']

def test_missing_upload(client):
    response = client.post('/api/predict', data={})
    assert response.status_code == 400
    assert response.get_json()['success'] is False

def test_file_limit(client):
    response = upload(client, b'x' * (MAX_FILE_BYTES + 1))
    assert response.status_code == 400
    assert response.get_json()['success'] is False

def test_request_limit(client):
    response = upload(client, b'x' * (MAX_FILE_BYTES + 2*1024*1024))
    assert response.status_code == 413
    assert response.get_json()['success'] is False

def test_recovery(client, validation_image):
    assert upload(client,b'bad').status_code == 400
    assert upload(client,validation_image.read_bytes()).status_code == 200
