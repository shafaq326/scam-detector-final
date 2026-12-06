(function () {
  const tabs = [["detector", "Detector", "/"], ["inbox", "Inbox", "/inbox"], ["ops", "Model Ops", "/ops"]];
  const current = document.body.dataset.page;
  const bar = document.getElementById("topbar");
  bar.className = "topbar";

  const brand = document.createElement("div");
  brand.className = "brand";
  const logo = document.createElement("span");
  logo.className = "logo";
  brand.append(logo, document.createTextNode("Scam Detector"));

  const nav = document.createElement("nav");
  nav.className = "tabs";
  for (const [key, label, href] of tabs) {
    const a = document.createElement("a");
    a.href = href;
    a.textContent = label;
    if (key === current) a.className = "active";
    nav.append(a);
  }

  const spacer = document.createElement("span");
  spacer.className = "spacer";
  const pill = document.createElement("span");
  pill.className = "pill grey";
  pill.textContent = "model ...";

  bar.append(brand, nav, spacer, pill);

  fetch("/health")
    .then(r => r.json())
    .then(h => { pill.textContent = h.model_loaded ? "model v" + h.model_version : "no model"; })
    .catch(() => { pill.textContent = "model offline"; });
})();