import { useEffect, useState } from "react";

const ACCEPT = ["image/jpeg", "image/png", "image/webp"];

export default function ImageUpload({ file, onChange, onError }) {
  const [preview, setPreview] = useState(null);
  const [drag, setDrag] = useState(false);

  useEffect(() => {
    if (!file) return setPreview(null);
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const pick = (f) => {
    if (!f) return;
    if (!ACCEPT.includes(f.type)) return onError("Format non supporté : utilisez une photo JPEG, PNG ou WEBP.");
    if (f.size > 10 * 1024 * 1024) return onError("Photo trop lourde (10 Mo maximum).");
    onError(null);
    onChange(f);
  };

  return (
    <div className="upload">
      <label
        className={`dropzone ${drag ? "drag" : ""} ${preview ? "has-img" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]); }}
      >
        <input type="file" accept={ACCEPT.join(",")} onChange={(e) => { pick(e.target.files[0]); e.target.value = ""; }} hidden />
        {preview ? (
          <img src={preview} alt="Votre voiture" />
        ) : (
          <div className="drop-text">
            <span className="drop-icon">📷</span>
            <b>Glissez une photo ici</b>
            <span>ou cliquez pour choisir un fichier</span>
            <small>Vue de face de préférence</small>
          </div>
        )}
      </label>
      {file && (
        <div className="file-row">
          <span>{file.name}</span>
          <button type="button" className="link" onClick={() => onChange(null)}>Retirer</button>
        </div>
      )}
    </div>
  );
}
