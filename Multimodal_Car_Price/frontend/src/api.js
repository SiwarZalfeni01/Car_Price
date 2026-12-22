const BASE = import.meta.env.VITE_API_URL || "";

async function handle(res) {
  let body = null;
  try {
    body = await res.json();
  } catch {
    /* empty body */
  }
  if (!res.ok) {
    const d = body?.detail;
    const errors = Array.isArray(d?.errors)
      ? d.errors
      : Array.isArray(d)
      ? d.map((e) => `${(e.loc || []).slice(-1)[0]} : ${e.msg}`)
      : [typeof d === "string" ? d : d?.message || `Erreur ${res.status}`];
    const err = new Error(errors.join(" "));
    err.errors = errors;
    throw err;
  }
  return body;
}

export const getMetadata = () => fetch(`${BASE}/api/metadata`).then(handle);

export function predict(mode, features, file) {
  if (mode === "tabular") {
    return fetch(`${BASE}/api/predict/tabular`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(features),
    }).then(handle);
  }
  const fd = new FormData();
  fd.append("file", file);
  if (mode === "multimodal") {
    Object.entries(features).forEach(([k, v]) => {
      if (v !== null && v !== undefined && v !== "") fd.append(k, v);
    });
  }
  return fetch(`${BASE}/api/predict/${mode}`, { method: "POST", body: fd }).then(handle);
}
