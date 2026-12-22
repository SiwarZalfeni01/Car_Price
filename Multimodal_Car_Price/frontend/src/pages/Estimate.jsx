import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { getMetadata, predict } from "../api.js";
import { MODES } from "../modes.js";
import FeatureForm, { EMPTY_FEATURES } from "../components/FeatureForm.jsx";
import ImageUpload from "../components/ImageUpload.jsx";

export default function Estimate() {
  const [params, setParams] = useSearchParams();
  const mode = MODES.some((m) => m.key === params.get("mode")) ? params.get("mode") : "tabular";
  const [meta, setMeta] = useState(null);
  const [metaError, setMetaError] = useState(null);
  const [features, setFeatures] = useState(EMPTY_FEATURES);
  const [file, setFile] = useState(null);
  const [errors, setErrors] = useState([]);
  const [loading, setLoading] = useState(false);
  const navigate = useNavigate();

  useEffect(() => {
    getMetadata().then(setMeta).catch((e) => setMetaError(e.message));
  }, []);

  const needsImage = mode !== "tabular";
  const needsFeatures = mode !== "image";
  const available = meta?.available_modes ?? [];

  const submit = async (e) => {
    e.preventDefault();
    const errs = [];
    if (needsImage && !file) errs.push("Veuillez ajouter une image.");
    if (needsFeatures) {
      if (!features.Brand) errs.push("La marque est obligatoire.");
      if (!features.Model) errs.push("Le modèle est obligatoire.");
      if (features.Registration_Year === "") errs.push("L'année est obligatoire.");
      if (features.Mileage === "") errs.push("Le kilométrage est obligatoire.");
    }
    setErrors(errs);
    if (errs.length) return;

    const clean = Object.fromEntries(
      Object.entries(features).map(([k, v]) => [k, v === "" ? null : v])
    );
    setLoading(true);
    try {
      const res = await predict(mode, clean, file);
      navigate("/result", { state: { result: res, mode, features: needsFeatures ? clean : null, fileName: file?.name } });
    } catch (err) {
      setErrors(err.errors ?? [err.message || "Impossible de contacter l'API."]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <form onSubmit={submit} className="estimate">
      <h1>Nouvelle estimation</h1>
      {metaError && <div className="alert">API indisponible : {metaError}. Lancez le backend (uvicorn backend.main:app).</div>}

      <div className="tabs" role="tablist">
        {MODES.map((m) => (
          <button
            type="button" role="tab" key={m.key}
            className={m.key === mode ? "active" : ""}
            aria-selected={m.key === mode}
            onClick={() => { setParams({ mode: m.key }); setErrors([]); }}
          >
            <span>{m.icon}</span> {m.title}
            {meta && !available.includes(m.key) && <small className="badge">non entraîné</small>}
          </button>
        ))}
      </div>
      <p className="muted">{MODES.find((m) => m.key === mode).desc}</p>

      <div className={needsImage && needsFeatures ? "two-cols" : ""}>
        {needsImage && (
          <section className="panel">
            <h2>Image</h2>
            <ImageUpload file={file} onChange={setFile} onError={(m) => setErrors(m ? [m] : [])} />
          </section>
        )}
        {needsFeatures && (
          <section className="panel">
            <h2>Caractéristiques</h2>
            <FeatureForm meta={meta} values={features} onChange={setFeatures} />
          </section>
        )}
      </div>

      {errors.length > 0 && (
        <div className="alert" role="alert">
          <ul>{errors.map((e) => <li key={e}>{e}</li>)}</ul>
        </div>
      )}

      <button className="btn primary" type="submit" disabled={loading}>
        {loading ? "Estimation en cours…" : "Estimer le prix"}
      </button>
    </form>
  );
}
