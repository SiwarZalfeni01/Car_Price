export const MODE_LABEL = {
  image: "la photo",
  tabular: "vos informations",
  multimodal: "la photo + vos informations",
};
export const gbp = (v) =>
  new Intl.NumberFormat("en-GB", { style: "currency", currency: "GBP", maximumFractionDigits: 0 }).format(v);
