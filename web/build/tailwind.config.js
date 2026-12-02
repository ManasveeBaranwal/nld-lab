// Tailwind build for the NLD-Lab web app (tokens from the Google Stitch design, day + night via CSS variables).
const v = (name) => `rgb(var(--c-${name}) / <alpha-value>)`;
const names = ["surface", "surface-dim", "surface-container-lowest", "surface-container-low", "surface-container",
  "surface-container-high", "surface-container-highest", "on-surface", "on-surface-variant", "outline",
  "outline-variant", "primary", "on-primary", "primary-container", "on-primary-container", "primary-fixed",
  "on-primary-fixed", "secondary-container", "on-secondary-container", "surface-card", "border-subtle",
  "status-sage", "status-amber", "status-coral", "source-blue", "error", "error-container", "on-error-container",
  "warn-surface", "plot", "inverse-surface", "inverse-on-surface", "primary-fixed-dim"];
const colors = Object.fromEntries(names.map((n) => [n, v(n)]));
module.exports = {
  darkMode: "class",
  content: ["../static/index.html", "../static/js/**/*.js"],
  theme: {
    extend: {
      colors,
      borderRadius: { DEFAULT: "0.25rem", lg: "0.5rem", xl: "0.75rem", full: "9999px" },
      spacing: { "space-xs": "0.25rem", "space-sm": "0.5rem", "space-md": "1rem", "space-lg": "1.5rem",
        "space-xl": "2.5rem", gutter: "1.5rem", margin: "2rem" },
      fontFamily: { sans: ["Inter", "system-ui", "sans-serif"], mono: ["JetBrains Mono", "ui-monospace", "monospace"] },
      fontSize: {
        "headline-lg": ["28px", { lineHeight: "36px", letterSpacing: "-0.02em", fontWeight: "600" }],
        "headline-md": ["22px", { lineHeight: "30px", letterSpacing: "-0.015em", fontWeight: "600" }],
        "headline-sm": ["18px", { lineHeight: "26px", letterSpacing: "-0.01em", fontWeight: "600" }],
        "title-md": ["15px", { lineHeight: "22px", fontWeight: "600" }],
        "body-lg": ["15px", { lineHeight: "24px" }],
        "body-md": ["14px", { lineHeight: "22px" }],
        "body-sm": ["13px", { lineHeight: "20px" }],
        "label-md": ["12px", { lineHeight: "16px", letterSpacing: "0.01em", fontWeight: "500" }],
        "label-sm": ["11px", { lineHeight: "14px", letterSpacing: "0.02em", fontWeight: "500" }],
        "mono-equation": ["13px", { lineHeight: "22px" }],
        "mono-data": ["12px", { lineHeight: "18px", fontWeight: "500" }],
      },
    },
  },
  plugins: [],
};
