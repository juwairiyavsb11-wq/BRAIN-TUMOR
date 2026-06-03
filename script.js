const imageUpload = document.getElementById('imageUpload');
const imagePreview = document.getElementById('imagePreview');
const predictBtn = document.getElementById('predictBtn');
const resultDiv = document.getElementById('result');
const loading = document.getElementById('loading');

imageUpload.addEventListener('change', function() {
    const file = this.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            imagePreview.src = e.target.result;
            imagePreview.style.display = 'block';
            predictBtn.style.display = 'block';
            resultDiv.style.display = 'none';
        }
        reader.readAsDataURL(file);
    }
});

predictBtn.addEventListener('click', function() {
    const file = imageUpload.files[0];
    const formData = new FormData();
    formData.append('file', file);

    loading.style.display = 'block';
    resultDiv.style.display = 'none';

    fetch('/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        loading.style.display = 'none';
        resultDiv.style.display = 'block';
        
        document.getElementById('classResult').innerText = data.class;
        document.getElementById('confResult').innerText = data.confidence;

        if (data.segmentation) {
            document.getElementById('segContainer').style.display = 'block';
            document.getElementById('segImage').src = 'data:image/jpeg;base64,' + data.segmentation;
        } else {
            document.getElementById('segContainer').style.display = 'none';
        }
    })
    .catch(error => {
        console.error('Error:', error);
        loading.style.display = 'none';
    });
});
