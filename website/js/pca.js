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

function renderPcaEquations(model) {
    const host = document.getElementById("pca-equations-table");
    host.replaceChildren();
    const table = document.createElement("table");
    table.className = "pca-equation-table";
    const thead = document.createElement("thead");
    const header = document.createElement("tr");
    ["Component", "Explained variance", "Linear combination of standardized stats"].forEach(label => {
        const th = document.createElement("th");
        th.textContent = label;
        header.appendChild(th);
    });
    thead.appendChild(header);
    const tbody = document.createElement("tbody");
    model.model.eigenpairs.slice(0, 6).forEach((pair, index) => {
        const row = document.createElement("tr");
        const pc = document.createElement("td");
        pc.textContent = "PC" + (index + 1);
        const variance = document.createElement("td");
        variance.textContent = (model.model.explainedVariance[index] * 100).toFixed(2) + "%";
        const formula = document.createElement("td");
        formula.className = "pca-equation-formula";
        formula.textContent = pair.vector.map((coefficient, featureIndex) => {
            const sign = coefficient < 0 ? " − " : " + ";
            const term = Math.abs(coefficient).toFixed(3) + " z(" + pcaFeatureLabel(PCA_FEATURES[featureIndex]) + ")";
            return featureIndex === 0 ? (coefficient < 0 ? "−" : "") + term : sign + term;
        }).join("");
        row.append(pc, variance, formula);
        tbody.appendChild(row);
    });
    table.append(thead, tbody);
    host.appendChild(table);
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

function updatePcaExplorer(data) {
    const visualization = document.getElementById("pca-visualization")?.value || "variance";
    const population = document.getElementById("pca-population");
    if (population) population.textContent = data.length.toLocaleString() + " / " + pokemonData.length.toLocaleString() + " Pokémon";
    document.querySelectorAll(".pca-projection-control").forEach(control => {
        control.hidden = visualization !== "projection";
    });
    const panelIds = {
        variance: "pca-variance-panel",
        loadings: "pca-loadings-panel",
        equations: "pca-equations-panel",
        "subset-full": "pca-subset-full-panel",
        projection: "pca-projection-panel"
    };
    Object.values(panelIds).forEach(id => {
        document.getElementById(id).hidden = true;
    });
    document.getElementById(panelIds[visualization] || panelIds.variance).hidden = false;
    const empty = data.length < 2;
    document.getElementById("pca-empty-message").hidden = !empty;
    Object.values(panelIds).forEach(id => {
        document.getElementById(id).style.opacity = empty ? "0.25" : "1";
        document.getElementById(id).style.pointerEvents = empty ? "none" : "";
    });
    if (empty) return;

    const subsetModel = pcaModelForPopulation(data);
    if (!subsetModel) return;

    if (visualization === "variance") {
        renderPcaVarianceChart("pca-variance-chart", subsetModel.model);
    } else if (visualization === "loadings") {
        renderPcaLoadingsChart("pca-loadings-chart", subsetModel);
    } else if (visualization === "equations") {
        renderPcaEquations(subsetModel);
    } else if (visualization === "subset-full") {
        const fullModel = pcaModelForPopulation(pokemonData);
        if (!fullModel) return;
        renderPcaVarianceChart("pca-subset-variance-chart", subsetModel.model, true);
        renderPcaVarianceChart("pca-full-variance-chart", fullModel.model, true);
        renderPcaCongruence(subsetModel, fullModel);
    } else if (visualization === "projection") {
        const statX = document.getElementById("pca-projection-x").value;
        const statY = document.getElementById("pca-projection-y").value;
        if (statX === statY) {
            document.getElementById("pca-projection-y").value = PCA_FEATURES.find(stat => stat !== statX) || "Attack";
        }
        const selectedY = document.getElementById("pca-projection-y").value;
        const twoFeature = pcaTwoFeatureModel(data, subsetModel.statistics, statX, selectedY);
        if (!twoFeature) return;
        const sixFeatureScores = pcaSixFeatureScores(data, subsetModel);
        renderPcaProjection("pca-projection-2d-chart", data, twoFeature.scores, "PCA fitted to " + statX + " + " + selectedY, twoFeature.explainedVariance);
        renderPcaProjection("pca-projection-6d-chart", data, sixFeatureScores, "PCA fitted to all six base stats", subsetModel.model.explainedVariance);
    }
}
