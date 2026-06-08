import { useState, useRef } from 'react';
import axios from 'axios';
import { UploadCloud, Locate, Loader2 } from 'lucide-react';
import './index.css';

function App() {
  const [prompt, setPrompt] = useState('Locate the object');
  const [mode, setMode] = useState('locate'); // 'locate' | 'auto'
  const [imageUrl, setImageUrl] = useState('');
  const [imageBase64, setImageBase64] = useState('');
  const [previewImage, setPreviewImage] = useState(null);
  const [resultImage, setResultImage] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);

  const reset = () => {
    setResultImage(null);
    setError(null);
  };

  const handleImageUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onloadend = () => {
        setImageBase64(reader.result);
        setPreviewImage(reader.result);
        setImageUrl('');
        reset();
      };
      reader.readAsDataURL(file);
    }
  };

  const handleUrlChange = (e) => {
    setImageUrl(e.target.value);
    setPreviewImage(e.target.value);
    setImageBase64('');
    reset();
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!previewImage) { setError("Please provide an image URL or upload an image."); return; }
    if (mode === 'locate' && !prompt) { setError("Please provide a prompt."); return; }

    setLoading(true);
    reset();

    try {
      const payload = {};
      if (imageBase64) payload.image_base64 = imageBase64;
      else payload.image_url = imageUrl;

      let endpoint;
      if (mode === 'locate') {
        payload.prompt = prompt;
        endpoint = 'http://localhost:8001/api/locate';
      } else {
        endpoint = 'http://localhost:8003/api/analyze';
      }

      const { data } = await axios.post(endpoint, payload);

      if (data.success) {
        setResultImage(data.result_image_base64);
      } else {
        setError(data.error || "Failed to analyze image.");
      }
    } catch (err) {
      setError(err.response?.data?.detail || "An error occurred while connecting to the server.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <div className="glass-panel">
        <header className="header">
          <div className="logo-icon"><Locate size={28} /></div>
          <h1>LocateAnything <span>MLX</span></h1>
          <p>Open-Vocabulary Object Localization at Scale</p>
        </header>

        <main className="main-content">
          <div className="input-section">
            <form onSubmit={handleSubmit}>
              <div className="input-group">
                <label>Mode</label>
                <div style={{ display: 'flex', gap: '8px' }}>
                  <button
                    type="button"
                    className={`submit-btn ${mode === 'locate' ? '' : 'inactive'}`}
                    style={mode === 'locate' ? {} : { opacity: 0.45 }}
                    onClick={() => { setMode('locate'); reset(); }}
                  >
                    LocateAnything (prompt)
                  </button>
                  <button
                    type="button"
                    className={`submit-btn ${mode === 'auto' ? '' : 'inactive'}`}
                    style={mode === 'auto' ? {} : { opacity: 0.45 }}
                    onClick={() => { setMode('auto'); reset(); }}
                  >
                    2-Stage Auto Detect
                  </button>
                </div>
              </div>

              {mode === 'locate' && (
                <div className="input-group">
                  <label>Target Object Prompt</label>
                  <input
                    type="text"
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    placeholder="e.g. 'Locate the red car'"
                    className="input-field"
                  />
                </div>
              )}

              <div className="input-group">
                <label>Image URL</label>
                <input
                  type="text"
                  value={imageUrl}
                  onChange={handleUrlChange}
                  placeholder="https://example.com/image.jpg"
                  className="input-field"
                  disabled={!!imageBase64}
                />
              </div>

              <div className="divider"><span>OR</span></div>

              <div
                className={`upload-area ${imageBase64 ? 'active' : ''}`}
                onClick={() => fileInputRef.current.click()}
              >
                <input
                  type="file"
                  ref={fileInputRef}
                  onChange={handleImageUpload}
                  accept="image/*"
                  hidden
                />
                <UploadCloud size={32} className="upload-icon" />
                <p>Click to upload an image from your computer</p>
              </div>

              {error && <div className="error-message">{error}</div>}

              <button type="submit" className="submit-btn" disabled={loading}>
                {loading
                  ? <><Loader2 size={20} className="spinner" /> Analyzing...</>
                  : <><Locate size={20} /> {mode === 'locate' ? 'Locate Object' : 'Detect All Objects'}</>}
              </button>
            </form>
          </div>

          <div className="preview-section">
            <div className="image-container">
              {resultImage ? (
                <img src={resultImage} alt="Result with detections" className="display-image fade-in" />
              ) : previewImage ? (
                <img src={previewImage} alt="Preview" className="display-image fade-in" />
              ) : (
                <div className="placeholder"><p>Image preview will appear here</p></div>
              )}
            </div>

          </div>
        </main>
      </div>
    </div>
  );
}

export default App;
