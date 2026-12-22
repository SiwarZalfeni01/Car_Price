export const EMPTY_FEATURES = {
  Brand: "", Model: "", Registration_Year: "", Mileage: "", Fuel_Type: "",
  Engine_Size: "", Body_Type: "", Gearbox: "", Door_num: "", Seat_num: "",
};

export const LABELS = {
  Brand: "Marque", Model: "Modèle", Registration_Year: "Année", Mileage: "Kilométrage (miles)",
  Fuel_Type: "Carburant", Engine_Size: "Cylindrée (L)", Body_Type: "Carrosserie", Gearbox: "Boîte de vitesses",
  Door_num: "Portes", Seat_num: "Sièges",
};

function Field({ name, required, children }) {
  return (
    <label className="field">
      <span>{LABELS[name]}{required && <em> *</em>}</span>
      {children}
    </label>
  );
}

export default function FeatureForm({ meta, values, onChange }) {
  const set = (k) => (e) => {
    const next = { ...values, [k]: e.target.value };
    if (k === "Brand") next.Model = "";
    onChange(next);
  };
  const models = meta?.models_by_brand?.[values.Brand] ?? [];
  const [ymin, ymax] = meta?.year_range ?? [1990, 2021];
  const options = (list) => (list ?? []).map((o) => <option key={o} value={o}>{o}</option>);

  return (
    <div className="fields">
      <Field name="Brand" required>
        <select value={values.Brand} onChange={set("Brand")}>
          <option value="">Choisir</option>
          {options(meta?.brands)}
        </select>
      </Field>
      <Field name="Model" required>
        <select value={values.Model} onChange={set("Model")} disabled={!values.Brand}>
          <option value="">{values.Brand ? "Choisir" : "Choisissez d'abord la marque"}</option>
          {options(models)}
        </select>
      </Field>
      <Field name="Registration_Year" required>
        <input type="number" min={ymin} max={2025} placeholder={`ex. ${ymax - 3}`} value={values.Registration_Year} onChange={set("Registration_Year")} />
      </Field>
      <Field name="Mileage" required>
        <input type="number" min="0" max="1000000" placeholder="ex. 45000" value={values.Mileage} onChange={set("Mileage")} />
      </Field>
      <Field name="Fuel_Type">
        <select value={values.Fuel_Type} onChange={set("Fuel_Type")}>
          <option value="">Optionnel</option>
          {options(meta?.fuel_types)}
        </select>
      </Field>
      <Field name="Gearbox">
        <select value={values.Gearbox} onChange={set("Gearbox")}>
          <option value="">Optionnel</option>
          {options(meta?.gearboxes)}
        </select>
      </Field>
      <Field name="Body_Type">
        <select value={values.Body_Type} onChange={set("Body_Type")}>
          <option value="">Optionnel</option>
          {options(meta?.body_types)}
        </select>
      </Field>
      <Field name="Engine_Size">
        <input type="number" min="0.5" max="8.5" step="0.1" placeholder="Optionnel" value={values.Engine_Size} onChange={set("Engine_Size")} />
      </Field>
      <Field name="Door_num">
        <input type="number" min="0" max="7" placeholder="Optionnel" value={values.Door_num} onChange={set("Door_num")} />
      </Field>
      <Field name="Seat_num">
        <input type="number" min="1" max="17" placeholder="Optionnel" value={values.Seat_num} onChange={set("Seat_num")} />
      </Field>
    </div>
  );
}
