// =========================================
// PRINCIPAL COMPONENT ANALYSIS EXPLORER
// =========================================

const PCA_CHART_CONFIG = { responsive: true, displaylogo: false, scrollZoom: true };

function pcaLayout(overrides = {}) {
    return {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { family: "Manrope, sans-serif", color: "#cbd5e1", size: 11 },
        margin: { l: 58, r: 58, t: 28, b: 58 },
        xaxis: { gridcolor: "rgba(148,163,184,.14)", zerolinecolor: "rgba(148,163,184,.28)", automargin: true },
        yaxis: { gridcolor: "rgba(148,163,184,.14)", zerolinecolor: "rgba(148,163,184,.28)", automargin: true },
        hoverlabel: { bgcolor: "#142235", bordercolor: "#3b536d", font: { color: "#f8fafc" } },
        ...overrides
    };
}

function pcaFeatureLabel(stat) {
    return stat === "Sp. Atk" ? "Sp. Atk" : stat === "Sp. Def" ? "Sp. Def" : stat;
}

function pcaModelForPopulation(data) {
    if (!Array.isArray(data) || data.length < 2) return null;
    const statistics = calculateStandardization(data);
    const model = calculateGlobalPCA(data, statistics);
    return model ? { data, statistics, model } : null;
}


function renderPcaFeatureGrid(population) {
    const pairs = population.model.eigenpairs.slice(0, 6);
    return Promise.all(pairs.map((pair, index) => {
        const element = document.getElementById("pca-feature-pc" + (index + 1) + "-chart");
        if (!element) return Promise.resolve();
        const values = pair.vector;
        return Plotly.react(element, [{
            type: "bar", orientation: "h",
            y: PCA_FEATURES.map(pcaFeatureLabel), x: values,
            marker: {
                color: values, colorscale: "RdBu", reversescale: true, cmin: -1, cmax: 1,
                showscale: index === 0,
                colorbar: index === 0 ? { title: "Loading", tickvals: [-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1], thickness: 12, len: 0.82 } : undefined
            },
            text: values.map(value => value.toFixed(3)),
            textposition: "outside", cliponaxis: false,
            hovertemplate: "%{y}<br>Coefficient: %{x:.4f}<extra></extra>"
        }], pcaLayout({
            title: { text: "PC" + (index + 1), font: { size: 13, color: "#e2e8f0" } },
            margin: { l: 76, r: 28, t: 42, b: 28 },
            xaxis: { title: "Eigenvector coefficient", range: [-1.2, 1.2], dtick: 0.25, tickangle: 0, automargin: true, zeroline: true, gridcolor: "rgba(148,163,184,.14)" },
            yaxis: { autorange: "reversed", automargin: true, tickangle: 0, gridcolor: "rgba(0,0,0,0)" },
            showlegend: false
        }), PCA_CHART_CONFIG);
    }));
}

function renderPcaPopulationComparison(elementId, subsetPopulation, fullPopulation) {
    const subset = subsetPopulation.model.explainedVariance.slice(0, 6).map(value => value * 100);
    const full = fullPopulation.model.explainedVariance.slice(0, 6).map(value => value * 100);
    const labels = subset.map((_, index) => "PC" + (index + 1));
    const cumulative = values => values.reduce((result, value, index) => {
        result.push((result[index - 1] || 0) + value);
        return result;
    }, []);
    const traces = [
        { type: "bar", name: "Current subset · Individual", x: labels, y: subset, offsetgroup: "subset",
          marker: { color: "#65d6d1" }, text: subset.map(value => value.toFixed(1) + "%"),
          textposition: "inside", insidetextanchor: "middle",
          hovertemplate: "%{x}<br>Subset: %{y:.2f}%<extra></extra>" },
        { type: "bar", name: "Full Pokédex · Individual", x: labels, y: full, offsetgroup: "full",
          marker: { color: "#8b79c6" }, text: full.map(value => value.toFixed(1) + "%"),
          textposition: "inside", insidetextanchor: "middle",
          hovertemplate: "%{x}<br>Full Pokédex: %{y:.2f}%<extra></extra>" },
        { type: "scatter", mode: "lines+markers", name: "Subset · Cumulative", x: labels, y: cumulative(subset), yaxis: "y2",
          line: { color: "#f5d66f", width: 2.5 }, marker: { size: 7 },
          hovertemplate: "%{x}<br>Subset cumulative: %{y:.2f}%<extra></extra>" },
        { type: "scatter", mode: "lines+markers", name: "Full · Cumulative", x: labels, y: cumulative(full), yaxis: "y2",
          line: { color: "#f28062", width: 2.5, dash: "dash" }, marker: { size: 7 },
          hovertemplate: "%{x}<br>Full cumulative: %{y:.2f}%<extra></extra>" }
    ];
    const element = document.getElementById(elementId);
    if (!element) return Promise.resolve();
    return Plotly.react(element, traces, pcaLayout({
        barmode: "group", margin: { l: 65, r: 70, t: 28, b: 90 },
        legend: { orientation: "h", y: -0.2, x: 0.5, xanchor: "center", font: { size: 10 } },
        xaxis: { title: "Principal Component", gridcolor: "rgba(0,0,0,0)" },
        yaxis: { title: "Individual explained variance (%)", range: [0, 100], ticksuffix: "%" },
        yaxis2: { title: "Cumulative explained variance (%)", overlaying: "y", side: "right", range: [0, 105], ticksuffix: "%", showgrid: false, zeroline: false }
    }), PCA_CHART_CONFIG);
}

function pcaVarianceTraces(model, prefix = "") {
    const explained = model?.explainedVariance || [];
    const labels = explained.map((_, i) => "PC" + (i + 1));
    let cumulative = 0;
    const cumulativeValues = explained.map(value => {
        cumulative += value * 100;
        return cumulative;
    });
    return [
        {
            type: "bar",
            name: prefix + "Individual variance",
            x: labels,
            y: explained.map(value => value * 100),
            marker: { color: explained.map((_, i) => (palettes.pca || {})["PC" + (i + 1)] || "#65d6d1") },
            text: explained.map(value => (value * 100).toFixed(1) + "%"),
            textposition: "inside",
            insidetextanchor: "middle",
            textfont: { color: "#f8fafc", size: 10 },
            hovertemplate: "%{x}<br>Explained: %{y:.2f}%<extra></extra>"
        },
        {
            type: "scatter",
            mode: "lines+markers",
            name: prefix + "Cumulative variance",
            x: labels,
            y: cumulativeValues,
            yaxis: "y2",
            line: { color: "#f5d66f", width: 2.5 },
            marker: { color: "#f5d66f", size: 7 },
            hovertemplate: "%{x}<br>Cumulative: %{y:.2f}%<extra></extra>"
        }
    ];
}

function renderPcaVarianceChart(elementId, model, compact = false) {
    const traces = pcaVarianceTraces(model);
    return Plotly.react(elementId, traces, pcaLayout({
        margin: compact ? { l: 48, r: 48, t: 22, b: 48 } : { l: 60, r: 60, t: 28, b: 58 },
        barmode: "group",
        legend: { orientation: "h", y: -0.22, x: 0.5, xanchor: "center", font: { size: 10 } },
        xaxis: { title: "Principal Component", gridcolor: "rgba(0,0,0,0)", automargin: true },
        yaxis: { title: "Individual explained variance (%)", range: [0, 100], ticksuffix: "%", rangemode: "tozero", gridcolor: "rgba(148,163,184,.14)" },
        yaxis2: { title: "Cumulative explained variance (%)", overlaying: "y", side: "right", range: [0, 105], ticksuffix: "%", showgrid: false, zeroline: false }
    }), PCA_CHART_CONFIG);
}

function renderPcaLoadingsChart(elementId, model) {
    const components = model.model.eigenpairs.slice(0, 6);
    const labels = PCA_FEATURES.map(pcaFeatureLabel);
    return Plotly.react(elementId, [{
        type: "heatmap",
        x: labels,
        y: components.map((_, i) => "PC" + (i + 1)),
        z: components.map(pair => pair.vector),
        zmin: -1,
        zmax: 1,
        colorscale: "RdBu",
        reversescale: true,
        xgap: 2,
        ygap: 3,
        colorbar: { title: "Loading", ticks: [-1, -0.5, 0, 0.5, 1] },
        customdata: components.map(pair => pair.vector.map(value => value.toFixed(3))),
        hovertemplate: "%{y} · %{x}<br>Coefficient: %{z:.4f}<extra></extra>"
    }], pcaLayout({
        margin: { l: 55, r: 70, t: 24, b: 58 },
        xaxis: { side: "bottom", automargin: true, gridcolor: "rgba(0,0,0,0)" },
        yaxis: { autorange: "reversed", automargin: true, gridcolor: "rgba(0,0,0,0)" }
    }), PCA_CHART_CONFIG);
}

function renderPcaCongruence(subsetModel, fullModel) {
    const subsetVectors = subsetModel.model.eigenpairs.slice(0, 6);
    const fullVectors = fullModel.model.eigenpairs.slice(0, 6);
    const similarity = subsetVectors.map(a => fullVectors.map(b =>
        Math.abs(a.vector.reduce((sum, value, index) => sum + value * b.vector[index], 0))
    ));
    return Plotly.react("pca-congruence-chart", [{
        type: "heatmap",
        x: fullVectors.map((_, i) => "Full PC" + (i + 1)),
        y: subsetVectors.map((_, i) => "Subset PC" + (i + 1)),
        z: similarity,
        zmin: 0,
        zmax: 1,
        colorscale: "Viridis",
        colorbar: { title: "|Cosine|", tickformat: ".1f" },
        text: similarity.map(row => row.map(value => value.toFixed(2))),
        texttemplate: "%{text}",
        hovertemplate: "%{y} vs %{x}<br>Absolute cosine similarity: %{z:.3f}<extra></extra>"
    }], pcaLayout({
        margin: { l: 80, r: 75, t: 22, b: 55 },
        xaxis: { automargin: true, gridcolor: "rgba(0,0,0,0)" },
        yaxis: { autorange: "reversed", automargin: true, gridcolor: "rgba(0,0,0,0)" }
    }), PCA_CHART_CONFIG);
}

function pcaTwoFeatureModel(data, statistics, statX, statY) {
    if (data.length < 2 || statX === statY) return null;
    const fields = [statX, statY];
    const rows = data.map(pokemon => fields.map(stat => getStandardizedValue(pokemon, stat, statistics)));
    const means = fields.map((_, index) => rows.reduce((sum, row) => sum + row[index], 0) / rows.length);
    const covariance = [[0, 0], [0, 0]];
    for (let i = 0; i < 2; i++) {
        for (let j = 0; j < 2; j++) {
            covariance[i][j] = rows.reduce((sum, row) =>
                sum + (row[i] - means[i]) * (row[j] - means[j]), 0
            ) / (rows.length - 1);
        }
    }
    const eigenpairs = jacobiEigenDecomposition(covariance);
    const totalVariance = eigenpairs.reduce((sum, pair) => sum + Math.max(0, pair.value), 0);
    const scores = rows.map(row => eigenpairs.slice(0, 2).map(pair =>
        row.reduce((sum, value, index) => sum + (value - means[index]) * pair.vector[index], 0)
    ));
    return {
        eigenpairs,
        explainedVariance: eigenpairs.map(pair => totalVariance > 0 ? Math.max(0, pair.value) / totalVariance : 0),
        scores
    };
}

function pcaSixFeatureScores(data, model) {
    const pairs = model.model.eigenpairs.slice(0, 2);
    return data.map(pokemon => {
        const standardized = PCA_FEATURES.map(stat =>
            getStandardizedValue(pokemon, stat, model.statistics) - (model.model.coordinateMeans[stat] || 0)
        );
        return pairs.map(pair => standardized.reduce((sum, value, index) => sum + value * pair.vector[index], 0));
    });
}

function renderPcaProjection(elementId, data, scores, title, explained) {
    const colors = data.map(pokemon => palettes.types?.[pokemon.type_1] || "#65d6d1");
    const customdata = data.map(pokemon => [
        pokemon.name || "Unknown",
        [pokemon.type_1, pokemon.type_2].filter(Boolean).join(" / ") || "Unknown"
    ]);
    return Plotly.react(elementId, [{
        type: "scattergl",
        mode: "markers",
        x: scores.map(score => score[0]),
        y: scores.map(score => score[1]),
        customdata,
        marker: { color: colors, size: 7, opacity: 0.78, line: { color: "rgba(255,255,255,.18)", width: 0.5 } },
        hovertemplate: "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>PC1: %{x:.3f}<br>PC2: %{y:.3f}<extra></extra>"
    }], pcaLayout({
        title: { text: title, font: { size: 13, color: "#e2e8f0" } },
        margin: { l: 55, r: 20, t: 48, b: 58 },
        xaxis: { title: "PC1 · " + (explained[0] * 100).toFixed(1) + "%", zeroline: true },
        yaxis: { title: "PC2 · " + (explained[1] * 100).toFixed(1) + "%", zeroline: true },
        showlegend: false
    }), PCA_CHART_CONFIG);
}


function renderPcaPopulationRadar(subsetPopulation, fullPopulation) {
    const stats = PCA_FEATURES, labels = stats.map(pcaFeatureLabel);
    const meanFor = population => stats.map(stat => {
        const values = population.data.map(pokemon => Number(pokemon[STAT_FIELDS[stat]])).filter(Number.isFinite);
        return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
    });
    const subsetMeans = meanFor(subsetPopulation), fullMeans = meanFor(fullPopulation);
    const theta = [...labels, labels[0]];
    const traces = [
        { type: "scatterpolar", mode: "lines+markers", name: "Current Subset", theta, r: [...subsetMeans, subsetMeans[0]],
          fill: "toself", fillcolor: "rgba(101,214,209,.13)", line: { color: "#65d6d1", width: 2.5 },
          marker: { color: "#65d6d1", size: 5 }, hovertemplate: "Current Subset<br>%{theta}: %{r:.2f}<extra></extra>" },
        { type: "scatterpolar", mode: "lines+markers", name: "Full Pokédex", theta, r: [...fullMeans, fullMeans[0]],
          fill: "toself", fillcolor: "rgba(139,121,198,.12)", line: { color: "#8b79c6", width: 2.5 },
          marker: { color: "#8b79c6", size: 5 }, hovertemplate: "Full Pokédex<br>%{theta}: %{r:.2f}<extra></extra>" }
    ];
    return Plotly.react("pca-population-radar-chart", traces, pcaLayout({
        height: 650, margin: { l: 85, r: 85, t: 35, b: 110 },
        legend: { orientation: "h", x: 0.5, xanchor: "center", y: -0.12, font: { size: 10 } },
        polar: {
            bgcolor: "rgba(8,18,31,.25)",
            radialaxis: { visible: true, range: [0, 255], tickvals: [0, 50, 100, 150, 200, 250], gridcolor: "#34475e", tickfont: { size: 9 } },
            angularaxis: { gridcolor: "#34475e", tickfont: { color: "#f1f5fb", size: 10 }, rotation: 90, direction: "clockwise" }
        }
    }), PCA_CHART_CONFIG);
}

function updatePcaExplorer(data) {
    const visualization = document.getElementById("pca-visualization")?.value || "variance";
    const population = document.getElementById("pca-population");
    if (population) population.textContent = data.length.toLocaleString() + " / " + pokemonData.length.toLocaleString() + " Pokémon";
    const panelIds = {
        variance: "pca-variance-panel",
        loadings: "pca-loadings-panel",
        features: "pca-features-panel",
        radar: "pca-radar-panel",
        similarity: "pca-similarity-panel"
    };
    Object.values(panelIds).forEach(id => {
        const panel = document.getElementById(id);
        if (panel) { panel.hidden = true; panel.style.opacity = "1"; panel.style.pointerEvents = ""; }
    });
    const activePanel = document.getElementById(panelIds[visualization] || panelIds.variance);
    if (activePanel) activePanel.hidden = false;
    const empty = data.length < 2;
    document.getElementById("pca-empty-message").hidden = !empty;
    Object.values(panelIds).forEach(id => {
        const panel = document.getElementById(id);
        if (panel) {
            panel.style.opacity = empty ? "0.25" : "1";
            panel.style.pointerEvents = empty ? "none" : "";
        }
    });
    if (empty) return;

    const subsetModel = pcaModelForPopulation(data);
    if (!subsetModel) return;

    if (visualization === "variance" || visualization === "radar" || visualization === "similarity") {
        const fullModel = pcaModelForPopulation(pokemonData);
        if (!fullModel) return;
        if (visualization === "variance") {
            renderPcaPopulationComparison("pca-variance-chart", subsetModel, fullModel);
        } else if (visualization === "radar") {
            renderPcaPopulationRadar(subsetModel, fullModel);
        } else {
            renderPcaCongruence(subsetModel, fullModel);
        }
    } else if (visualization === "loadings") {
        renderPcaLoadingsChart("pca-loadings-chart", subsetModel);
    } else if (visualization === "features") {
        renderPcaFeatureGrid(subsetModel);
    }
}
