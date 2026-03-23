const imageInput = document.getElementById("imageInput");
const previewImage = document.getElementById("previewImage");
const previewSection = document.getElementById("previewSection");
const predictBtn = document.getElementById("predictBtn");
const resetBtn = document.getElementById("resetBtn");
const loadingSection = document.getElementById("loadingSection");
const resultSection = document.getElementById("resultSection");
const predictionText = document.getElementById("predictionText");
const confidenceText = document.getElementById("confidenceText");
const confidenceBar = document.getElementById("confidenceBar");
const uploadText = document.getElementById("uploadText");

let selectedFile = null;

imageInput.addEventListener("change", function () {
  const file = this.files[0];

  if (file) {
    selectedFile = file;

    const reader = new FileReader();
    reader.onload = function (e) {
      previewImage.src = e.target.result;
      previewSection.style.display = "block";
      predictBtn.disabled = false;
      resultSection.style.display = "none";
      uploadText.textContent = file.name;
    };
    reader.readAsDataURL(file);
  }
});

predictBtn.addEventListener("click", async function () {
  if (!selectedFile) {
    alert("Please upload an image first.");
    return;
  }

  const formData = new FormData();
  formData.append("image", selectedFile);

  loadingSection.style.display = "block";
  resultSection.style.display = "none";
  predictBtn.disabled = true;

  try {
    const response = await fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      body: formData
    });

    const text = await response.text();

    let data;
    try {
      data = JSON.parse(text);
    } catch (e) {
      console.error("Server returned non-JSON response:", text);
      throw new Error("Server JSON ke badle HTML/page return kar raha hai. Backend route ya URL check karo.");
    }

    if (!response.ok) {
      throw new Error(data.error || "Prediction failed");
    }

    predictionText.textContent = data.prediction || "Unknown";
    confidenceText.textContent = `${data.confidence || 0}%`;
    confidenceBar.style.width = `${data.confidence || 0}%`;

    resultSection.style.display = "block";
  } catch (error) {
    console.error(error);
    alert(error.message);
  } finally {
    loadingSection.style.display = "none";
    predictBtn.disabled = false;
  }
});

resetBtn.addEventListener("click", function () {
  imageInput.value = "";
  selectedFile = null;
  previewImage.src = "";
  previewSection.style.display = "none";
  resultSection.style.display = "none";
  loadingSection.style.display = "none";
  predictBtn.disabled = true;
  confidenceBar.style.width = "0%";
  predictionText.textContent = "-";
  confidenceText.textContent = "-";
  uploadText.textContent = "Click to upload image";
});