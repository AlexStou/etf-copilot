// Draws every chart on the page that hasn't been drawn yet. Runs on page load and after
// HTMX adds a new answer.
(function () {
  const COLORS = ["#8a94a6", "#2f6fed", "#1aa37a", "#e0a100", "#c0392b"];

  function euro(v) {
    return "€" + Number(v).toLocaleString("en-US", { maximumFractionDigits: 0 });
  }

  function draw(canvas) {
    if (canvas.dataset.drawn || typeof Chart === "undefined") return;
    const dataEl = document.getElementById(canvas.dataset.chartId);
    if (!dataEl) return;
    const spec = JSON.parse(dataEl.textContent);

    const datasets = spec.datasets.map((d, i) => ({
      ...d,
      borderColor: spec.type === "line" ? COLORS[i] : undefined,
      // One colour per bar for a single series; one colour per series when bars are grouped.
      backgroundColor:
        spec.type === "bar" && spec.datasets.length === 1 ? COLORS.slice(0, d.data.length) : COLORS[i],
      pointRadius: 0,
      borderWidth: 2,
      fill: false,
    }));
    if (spec.reference !== undefined) {
      datasets.push({
        type: "line",
        label: spec.referenceLabel || "Money invested (€)",
        data: spec.labels.map(() => spec.reference),
        borderColor: "#333",
        borderDash: [6, 4],
        pointRadius: 0,
        borderWidth: 1.5,
      });
    }

    new Chart(canvas, {
      type: spec.type,
      data: { labels: spec.labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          title: { display: true, text: spec.title },
          tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${euro(c.parsed.y)}` } },
        },
        scales: {
          y: { ticks: { callback: (v) => euro(v) } },
          x: { ticks: { maxTicksLimit: 12 } },
        },
      },
    });
    canvas.dataset.drawn = "1";
  }

  function drawAll() {
    document.querySelectorAll("canvas.js-chart").forEach(draw);
  }

  document.addEventListener("DOMContentLoaded", drawAll);
  document.addEventListener("htmx:afterSwap", () => {
    drawAll();
    const box = document.getElementById("messages");
    if (box) box.scrollTop = box.scrollHeight;
  });
  window.addEventListener("load", () => {
    drawAll();
    const box = document.getElementById("messages");
    if (box) box.scrollTop = box.scrollHeight;
  });
})();
