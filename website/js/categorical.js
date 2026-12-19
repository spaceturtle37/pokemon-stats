// =========================================
// POKEMON STATS — CATEGORICAL EXPLORER
// =========================================

// Canonical Pokémon game type-chart order (rather than alphabetical order).
window.POKEMON_TYPE_ORDER = Object.freeze([
    "Normal", "Fighting", "Flying", "Poison", "Ground", "Rock", "Bug",
    "Ghost", "Steel", "Fire", "Water", "Grass", "Electric", "Psychic",
    "Ice", "Dragon", "Dark", "Fairy"
]);
window.sortPokemonTypes = values => {
    const order = new Map(window.POKEMON_TYPE_ORDER.map((type, index) => [type.toLowerCase(), index]));
    return [...values].sort((a, b) => {
        const left = String(a), right = String(b);
        const leftKey = left.toLowerCase(), rightKey = right.toLowerCase();
        const leftIndex = order.has(leftKey) ? order.get(leftKey) : (leftKey === "none" ? 99 : 100);
        const rightIndex = order.has(rightKey) ? order.get(rightKey) : (rightKey === "none" ? 99 : 100);
        return leftIndex - rightIndex || left.localeCompare(right);
    });
};

const CATEGORICAL_FIELDS = {
    stage: { label: "Current Evolution Stage", kind: "ordinal", order: ["Basic", "Stage 1", "Stage 2"], get: p => p.stage },
    number_of_stages: { label: "Evolution Line Length", kind: "ordinal", order: [1, 2, 3], get: p => p.number_of_stages },
    fractional_stage: { label: "Fractional Evolution Stage", kind: "ordinal", numericSort: true, get: p => { const stage = Number(p.stage), length = Number(p.number_of_stages); return Number.isFinite(stage) && length > 0 ? (stage / length).toFixed(3) + " (" + stage + "/" + length + ")" : "Unknown"; } },
    generation_introduced: { label: "Generation Introduced", kind: "ordinal", order: [1, 2, 3, 4, 5, 6, 7, 8, 9], get: p => p.generation_introduced },
    evolution_line_generation: { label: "Generation of Species", kind: "ordinal", order: [1, 2, 3, 4, 5, 6, 7, 8, 9], get: p => p.evolution_line_generation },
    type_1: { label: "Primary Type", kind: "nominal", get: p => p.type_1 },
    type_2: { label: "Secondary Type", kind: "nominal", get: p => p.type_2 || "None" },
    region: { label: "Region", kind: "nominal", get: p => p.region || "Unknown" },
    regional_form: { label: "Regional Form", kind: "nominal", get: p => p.regional_form || "None" },
    legendary_status: { label: "Legendary Status", kind: "nominal", get: p => p.is_legendary === true ? "Legendary" : p.is_mythical === true ? "Mythical" : p.is_mega !== true && Number(p.total) === 600 && Number(p.number_of_stages) === 3 ? "Pseudo-legendary" : "Standard" },
    is_baby: { label: "Baby Pokémon", kind: "nominal", get: p => p.is_baby === true ? "Baby" : "Not Baby" },
    is_last_stage: { label: "Final Evolution", kind: "nominal", get: p => p.is_last_stage === true ? "Final Stage" : "Not Final Stage" },
    is_alternate: { label: "Alternate Form", kind: "nominal", get: p => p.is_alternate === true ? "Alternate" : "Standard Form" },
    evolution_form: { label: "Evolution Form", kind: "nominal", get: p => p.is_mega === true ? "Mega" : ["kyogre-primal","groudon-primal"].includes(String(p.pokemon_id||"").toLowerCase()) ? "Primal" : "Standard" },
    paradox_status: { label: "Paradox Status", kind: "nominal", get: p => window.paradoxPokemonIds?.ancient?.has(String(p.pokemon_id||"").toLowerCase()) ? "Ancient Paradox" : window.paradoxPokemonIds?.future?.has(String(p.pokemon_id||"").toLowerCase()) ? "Future Paradox" : "Non-Paradox" },
    ultra_beast_status: { label: "Ultra Beast", kind: "nominal", get: p => window.ultraBeastPokemonIds?.has(String(p.pokemon_id||"").toLowerCase()) ? "Ultra Beast" : "Pokémon" },
    number_of_forms: { label: "Number of Forms", kind: "ordinal", get: p => window.pokemonNonRegionalFormCounts?.get(String(p.species_id??p.species??p.pokemon_id))?.size || 1 },
    number_of_types: { label: "Number of Types", kind: "ordinal", order: [1, 2], get: p => p.number_of_types }
};

const BASE_STAT_FIELDS = {"Total Stats":"total","HP":"hp","Attack":"attack","Defense":"defense","Sp. Atk":"sp_atk","Sp. Def":"sp_def","Speed":"speed"};
const CALCULATED_STAT_GROUPS = {"Combined Attributes":[["Total Attack","calc_total_attack"],["Total Defense","calc_total_defense"],["Offensive Pressure","calc_offensive_pressure"],["Defensive Bulk","calc_defensive_bulk"],["Physical Stats","calc_physical_stats"],["Special Stats","calc_special_stats"],["Vitality–Speed","calc_vitality_speed"]],"Specialization Differences":[["Attack − Defense","calc_attack_defense_diff"],["Sp. Atk − Sp. Def","calc_special_attack_defense_diff"],["Physical–Special Offense Differential","calc_physical_special_offense_diff"],["Physical–Special Defense Differential","calc_physical_special_defense_diff"],["Total Attack − Total Defense","calc_total_attack_defense_diff"],["Offensive Pressure − Defensive Bulk","calc_offense_defense_balance"]],"Balance Measures":[["Stat Range","calc_stat_range"],["Stat Standard Deviation","calc_stat_sd"],["Top Stat Gap","calc_top_stat_gap"],["Stat Half-IQR","calc_stat_half_iqr"],["Stat MAD","calc_stat_mad"],["Bottom Stat Gap","calc_bottom_stat_gap"]]};
const CALCULATED_STAT_FIELDS = {"Total Attack":"calc_total_attack","Total Defense":"calc_total_defense","Offensive Pressure":"calc_offensive_pressure","Defensive Bulk":"calc_defensive_bulk","Physical Stats":"calc_physical_stats","Special Stats":"calc_special_stats","Vitality–Speed":"calc_vitality_speed","Attack − Defense":"calc_attack_defense_diff","Sp. Atk − Sp. Def":"calc_special_attack_defense_diff","Physical–Special Offense Differential":"calc_physical_special_offense_diff","Physical–Special Defense Differential":"calc_physical_special_defense_diff","Total Attack − Total Defense":"calc_total_attack_defense_diff","Offensive Pressure − Defensive Bulk":"calc_offense_defense_balance","Stat Range":"calc_stat_range","Stat Standard Deviation":"calc_stat_sd","Top Stat Gap":"calc_top_stat_gap","Stat Half-IQR":"calc_stat_half_iqr","Stat MAD":"calc_stat_mad","Bottom Stat Gap":"calc_bottom_stat_gap"};
const PCA_6X6_STAT_FIELDS = Object.fromEntries(Array.from({length:6}, (_,i)=>["PC"+(i+1),"calc_pca_pc"+(i+1)]));
const CATEGORICAL_STATS = { ...BASE_STAT_FIELDS, ...CALCULATED_STAT_FIELDS, ...PCA_6X6_STAT_FIELDS };

function calculatePokemonStatValues(pokemon) {
    const values = [pokemon.hp, pokemon.attack, pokemon.defense, pokemon.sp_atk, pokemon.sp_def, pokemon.speed].map(Number);
    if (!values.every(Number.isFinite)) return;
    const [hp, attack, defense, spAtk, spDef, speed] = values;
    const totalAttack = attack + spAtk, totalDefense = defense + spDef;
    const offensivePressure = totalAttack + speed, defensiveBulk = hp + totalDefense;
    const sorted = [...values].sort((a, b) => a - b);
    const median = list => list.length % 2 ? list[(list.length - 1) / 2] : (list[list.length / 2 - 1] + list[list.length / 2]) / 2;
    const quantile = (list, p) => { const pos = (list.length - 1) * p, lo = Math.floor(pos), hi = Math.ceil(pos); return list[lo] + (list[hi] - list[lo]) * (pos - lo); };
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    const mad = median(values.map(value => Math.abs(value - median(values))).sort((a, b) => a - b));
    const descending = [...sorted].reverse();
    Object.assign(pokemon, {
        calc_total_attack: totalAttack, calc_total_defense: totalDefense,
        calc_offensive_pressure: offensivePressure, calc_defensive_bulk: defensiveBulk,
        calc_physical_stats: attack + defense, calc_special_stats: spAtk + spDef, calc_vitality_speed: hp + speed,
        calc_attack_defense_diff: attack - defense, calc_special_attack_defense_diff: spAtk - spDef,
        calc_physical_special_offense_diff: attack - spAtk, calc_physical_special_defense_diff: defense - spDef,
        calc_total_attack_defense_diff: totalAttack - totalDefense,
        calc_offense_defense_balance: offensivePressure - defensiveBulk,
        calc_stat_range: sorted[5] - sorted[0],
        calc_stat_sd: Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length),
        calc_top_stat_gap: descending[0] - descending[1],
        calc_stat_half_iqr: (quantile(sorted, 0.75) - quantile(sorted, 0.25)) / 2,
        calc_stat_mad: mad, calc_bottom_stat_gap: sorted[1] - sorted[0]
    });
}
function populateCalculatedPokemonStats(data) { data.forEach(calculatePokemonStatValues); }
function ensurePca6x6Scores(data) {
    if (typeof calculateGlobalPCA !== "function" || !Array.isArray(pokemonData) || pokemonData.length < 2 || !standardizationReference) return;
    const referenceData = standardizationMethod === "full" ? pokemonData : (data?.length >= 2 ? data : pokemonData);
    const statistics = standardizationReference || calculateStandardization(referenceData);
    const model = calculateGlobalPCA(referenceData, statistics);
    if (!model?.eigenpairs?.length) return;
    const components = model.eigenpairs.slice().sort((a,b)=>b.value-a.value).slice(0,6);
    pokemonData.forEach(pokemon => {
        const vector = PCA_FEATURES.map(stat => getStandardizedValue(pokemon, stat, statistics) - (model.coordinateMeans?.[stat] || 0));
        components.forEach((component,index) => {
            pokemon[PCA_6X6_STAT_FIELDS["PC"+(index+1)]] = vector.reduce((sum,value,i)=>sum+value*component.vector[i],0);
        });
    });
    Object.keys(PCA_6X6_STAT_FIELDS).forEach((label,index) => {
        const values = referenceData.map(pokemon => Number(pokemon[PCA_6X6_STAT_FIELDS[label]])).filter(Number.isFinite);
        const mean = values.length ? values.reduce((sum,value)=>sum+value,0)/values.length : 0;
        const variance = values.length ? values.reduce((sum,value)=>sum+(value-mean)**2,0)/values.length : 0;
        statistics[label] = {mean, standardDeviation: Math.sqrt(variance) || 1};
    });
}
function addQuantitativeStatOptions(select, prefix = "") {
    if (!select) return;
    const appendGroup = (label, entries) => {
        const group = document.createElement("optgroup"); group.label = label;
        entries.forEach(([name]) => group.appendChild(new Option(categoricalStatLabel(name), prefix + name)));
        select.appendChild(group);
    };
    appendGroup("Base Stats", Object.keys(BASE_STAT_FIELDS).map(name => [name]));
    Object.entries(CALCULATED_STAT_GROUPS).forEach(([label, entries]) => appendGroup(label, entries));
    appendGroup("PCA 6x6 Stats", Object.keys(PCA_6X6_STAT_FIELDS).map(name => [name]));
}

const CATEGORICAL_COLORS = [
    "#56B4E9", "#E69F00", "#009E73", "#CC79A7",
    "#D55E00", "#0072B2", "#F0E442", "#882255",
    "#44AA99", "#999933", "#332288", "#AA4499"
];

let categoricalPlotMode = "bubble";
const categoricalStatLabel = stat => stat;
function getExplorerStatValue(pokemon, stat) {
    const raw = Number(pokemon[CATEGORICAL_STATS[stat]]);
    if (!isStandardizedView) return raw;
    const reference = standardizationReference?.[stat];
    if (!reference || !Number.isFinite(reference.standardDeviation) || reference.standardDeviation === 0) return raw;
    return (raw - reference.mean) / reference.standardDeviation;
}
function explorerStatAxisLabel(stat) {
    return categoricalStatLabel(stat) + (isStandardizedView ? " (z-score)" : "");
}

let showResidualSegments = true;
let lastQuantitativeData = null;

const QUANTITATIVE_STATS = { ...BASE_STAT_FIELDS, ...CALCULATED_STAT_FIELDS, ...PCA_6X6_STAT_FIELDS };

function initializeQuantitativeExplorer() {
    const modeSelect = document.getElementById("quantitative-plot-type");
    if (!modeSelect) return;
    modeSelect.value = "marginal";
    const toggle = document.getElementById("residual-segments-toggle");
    if (toggle && !toggle.dataset.bound) {
        toggle.dataset.bound = "true";
        toggle.addEventListener("click", () => {
            showResidualSegments = !showResidualSegments;
            toggle.textContent = showResidualSegments ? "Hide residual segments" : "Show residual segments";
            toggle.classList.toggle("active", showResidualSegments);
            toggle.setAttribute("aria-pressed", String(showResidualSegments));
            if (lastQuantitativeData) renderQuantitativeExplorer(lastQuantitativeData);
        });
    }
}

function normalQuantile(probability) {
    // Peter J. Acklam's rational approximation to the inverse standard-normal CDF.
    const a = [-39.6968302866538, 220.946098424521, -275.928510446969, 138.357751867269, -30.6647980661472, 2.50662827745924];
    const b = [-54.4760987982241, 161.585836858041, -155.698979859887, 66.8013118877197, -13.2806815528857];
    const c = [-0.00778489400243029, -0.322396458041136, -2.40075827716184, -2.54973253934373, 4.37466414146497, 2.93816398269878];
    const d = [0.00778469570904146, 0.32246712907004, 2.445134137143, 3.75440866190742];
    const low = 0.02425, high = 1 - low;
    if (probability <= 0 || probability >= 1) return NaN;
    if (probability < low) {
        const q = Math.sqrt(-2 * Math.log(probability));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    if (probability > high) {
        const q = Math.sqrt(-2 * Math.log(1 - probability));
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    const q = probability - 0.5, r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

function sampleQuantile(sorted, probability) {
    if (!sorted.length) return NaN;
    const position = (sorted.length - 1) * probability;
    const lower = Math.floor(position), upper = Math.ceil(position);
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

function renderQuantitativeExplorer(data) {
    const chart = document.getElementById("quantitative-chart");
    if (!chart || !window.Plotly || !data) return;

    lastQuantitativeData = data;
    const mode = document.getElementById("quantitative-plot-type").value;
    const residualView = document.getElementById("residual-diagnostic-view");
    if (mode === "residuals") {
        chart.style.display = "none";
        residualView.hidden = false;
        residualView.style.display = "flex";
    } else {
        chart.style.display = "block";
        chart.style.width = "100%";
        chart.style.height = "550px";
        residualView.hidden = true;
        residualView.style.display = "none";
    }
    if (mode === "marginal" || mode === "scatter") return Promise.resolve();
    const xName = document.getElementById("x-axis").value;
    const yName = document.getElementById("y-axis").value;
    const xField = QUANTITATIVE_STATS[xName], yField = QUANTITATIVE_STATS[yName];
    const points = data.map(p => ({ pokemon: p, name: p.name || "Pokémon", x: getExplorerStatValue(p, xName), y: getExplorerStatValue(p, yName) }))
        .filter(p => Number.isFinite(p.x) && Number.isFinite(p.y));
    const xs = points.map(p => p.x), ys = points.map(p => p.y);
    const traces = [];
    if (!points.length) {
        document.getElementById("quantitative-chart-title").textContent = yName + " vs " + xName;
        document.getElementById("quantitative-population").textContent = "0 Pokémon";
        document.getElementById("quantitative-chart-caption").textContent = "No Pokémon match the current filters and selection.";
        if (mode === "residuals") {
            const emptyLayout = (xTitle,yTitle,message,height) => ({
                ...categoricalBaseLayout(xTitle,yTitle),height,
                annotations:[{text:message,showarrow:false,x:.5,y:.5,xref:"paper",yref:"paper",font:{color:"#c5d0de"}}]
            });
            return Promise.all([
                Plotly.react(document.getElementById("residual-original-chart"),[],emptyLayout(xName,yName,"No Pokémon match the current filters",390),{responsive:true,displaylogo:false}),
                Plotly.react(document.getElementById("residual-vs-x-chart"),[],emptyLayout(xName,"Residual ("+yName+")","No residuals to display",300),{responsive:true,displaylogo:false})
            ]);
        }
        return Plotly.react(chart,[],{
            ...categoricalBaseLayout(xName,yName),autosize:true,height:550,
            annotations:[{text:"No Pokémon match the current filters",showarrow:false,x:.5,y:.5,xref:"paper",yref:"paper",font:{color:"#c5d0de"}}]
        },{responsive:true,displaylogo:false});
    }
    let title = xName + " vs " + yName;
    let caption = "";
    let xTitle = xName, yTitle = yName;

    if (mode === "density") {
        traces.push({
            type: "histogram2dcontour", x: xs, y: ys, ncontours: 18,
            colorscale: [[0, "#152338"], [0.35, "#247c91"], [1, "#65d6d1"]],
            contours: { coloring: "fill", showlines: true },
            colorbar: { title: "Density", tickfont: { color: "#c5d0de" } },
            hovertemplate: xName + ": %{x:"+(isStandardizedView || /^PC[1-6]$/.test(xName)?".2f":".0f")+"}<br>" + yName + ": %{y:"+(isStandardizedView || /^PC[1-6]$/.test(yName)?".2f":".0f")+"}<br>Density: %{z}<extra></extra>"
        });
        caption = "Smoothed 2D density contours show where Pokémon are concentrated. This is useful when individual scatter points overlap heavily.";
        title = "2D Density: " + yName + " vs " + xName;
    } else if (mode === "histogram2d") {
        const xBinSize = (isStandardizedView || /^PC[1-6]$/.test(xName)) ? 0.25 : 10;
        const yBinSize = (isStandardizedView || /^PC[1-6]$/.test(yName)) ? 0.25 : 10;
        const xStart = Math.floor(Math.min(...xs) / xBinSize) * xBinSize;
        const yStart = Math.floor(Math.min(...ys) / yBinSize) * yBinSize;
        const nx = Math.max(1, Math.ceil((Math.max(...xs) - xStart) / xBinSize) + 1);
        const ny = Math.max(1, Math.ceil((Math.max(...ys) - yStart) / yBinSize) + 1);
        const z = Array.from({ length: ny }, () => Array(nx).fill(0));
        points.forEach(point => {
            const ix = Math.min(nx - 1, Math.floor((point.x - xStart) / xBinSize));
            const iy = Math.min(ny - 1, Math.floor((point.y - yStart) / yBinSize));
            z[iy][ix] += 1;
        });
        const xCenters = Array.from({ length: nx }, (_, i) => xStart + (i + 0.5) * xBinSize);
        const yCenters = Array.from({ length: ny }, (_, i) => yStart + (i + 0.5) * yBinSize);
        const custom = z.map((row, iy) => row.map((count, ix) => [
            xStart + ix * xBinSize, xStart + (ix + 1) * xBinSize,
            yStart + iy * yBinSize, yStart + (iy + 1) * yBinSize, count
        ]));
        traces.push({
            type: "heatmap", x: xCenters, y: yCenters, z, customdata: custom,
            colorscale: [[0, "#152338"], [0.35, "#247c91"], [1, "#65d6d1"]],
            colorbar: { title: "Pokémon", tickfont: { color: "#c5d0de" } },
            hovertemplate: xName + ": [%{customdata[0]:"+(isStandardizedView || /^PC[1-6]$/.test(xName)?".2f":".0f")+"}, %{customdata[1]:"+(isStandardizedView || /^PC[1-6]$/.test(xName)?".2f":".0f")+"}]<br>" + yName + ": [%{customdata[2]:"+(isStandardizedView || /^PC[1-6]$/.test(yName)?".2f":".0f")+"}, %{customdata[3]:"+(isStandardizedView || /^PC[1-6]$/.test(yName)?".2f":".0f")+"}]<br>Pokémon: %{customdata[4]}<extra></extra>"
        });
        caption = `Each cell counts Pokémon in fixed intervals (${xBinSize} on X, ${yBinSize} on Y).`;
        title = "2D Histogram: " + yName + " vs " + xName;
    } else if (mode === "residuals") {
        const n = points.length;
        const meanX = xs.reduce((a, b) => a + b, 0) / n;
        const meanY = ys.reduce((a, b) => a + b, 0) / n;
        const varianceX = xs.reduce((sum, x) => sum + (x - meanX) ** 2, 0);
        const slope = varianceX ? xs.reduce((sum, x, i) => sum + (x - meanX) * (ys[i] - meanY), 0) / varianceX : 0;
        const intercept = meanY - slope * meanX;
        const fitted = points.map(p => intercept + slope * p.x);
        const residuals = points.map((p, i) => p.y - fitted[i]);
        const minX = Math.min(...xs), maxX = Math.max(...xs);
        const lineX = minX === maxX ? [minX - 1, maxX + 1] : [minX, maxX];
        const lineY = lineX.map(x => intercept + slope * x);
        const colorMode = document.getElementById("color-by")?.value || "type";
        const primaryType = document.getElementById("type-filter")?.value || "all";
        const secondaryType = document.getElementById("secondary-type-filter")?.value || "all";
        const quantitativeColor = isQuantitativeColorMode(colorMode);
        const colorMap = quantitativeColor ? null : getCategoryColorMap(colorMode, primaryType, secondaryType);
        const pointColors = points.map(p => quantitativeColor
            ? getQuantitativeColorValue(p.pokemon, colorMode)
            : getCategoryColor(getColorCategory(p.pokemon, colorMode, primaryType, secondaryType), colorMode, colorMap));
        const hoverNames = points.map(p => p.name);
        const residualMarker = { size: 7, opacity: 0.72, line: { color: "#0c1422", width: 0.5 } };
        if (quantitativeColor) {
            const colorRange = getQuantitativeColorScale(colorMode);
            Object.assign(residualMarker, { color: pointColors, cmin: colorRange.min, cmax: colorRange.max,
                colorscale: CONTINUOUS_COLOR_SCALE, showscale: true, colorbar: quantitativeColorbar(colorMode) });
        } else residualMarker.color = pointColors;
        const segmentX = [], segmentY = [];
        if (showResidualSegments) {
            points.forEach((p, i) => {
                segmentX.push(p.x, p.x, null);
                segmentY.push(p.y, fitted[i], null);
            });
        }
        const topTraces = [
            {
                type: "scatter", mode: "markers", name: "Pokémon",
                x: xs, y: ys, text: hoverNames,
                customdata: points.map((p, i) => [p.x, p.y, p.pokemon.type_1, p.pokemon.type_2, p.pokemon.total, p.pokemon.hp, p.pokemon.attack, p.pokemon.defense, p.pokemon.sp_atk, p.pokemon.sp_def, p.pokemon.speed, p.pokemon.image_url || (p.pokemon.image_file_path ? "../" + p.pokemon.image_file_path : ""), p.pokemon.pokedex_number, pokemonRowIds?.get?.(p.pokemon) ?? -1]),
                marker: { ...residualMarker },
                hovertemplate: "%{text}<br>" + xName + ": %{x:"+(isStandardizedView || /^PC[1-6]$/.test(xName)?".2f":".0f")+"}<br>" + yName + ": %{y:"+(isStandardizedView || /^PC[1-6]$/.test(yName)?".2f":".0f")+"}<extra></extra>"
            },
            {
                type: "scatter", mode: "lines", name: "Linear fit",
                x: lineX, y: lineY, line: { color: "#f5d66f", width: 2.5 },
                hovertemplate: "Fitted " + yName + ": %{y:"+(isStandardizedView || /^PC[1-6]$/.test(yName)?".2f":".0f")+"}<extra></extra>"
            }
        ];
        if (showResidualSegments) topTraces.push({
            type: "scatter", mode: "lines", name: "Residual segments",
            x: segmentX, y: segmentY, line: { color: "#f1f5fb", width: 1, dash: "dot" },
            hoverinfo: "skip", showlegend: true
        });
        const bottomTraces = [
            {
                type: "scatter", mode: "markers", name: "Residuals",
                x: xs, y: residuals, text: hoverNames,
                customdata: points.map((p, i) => [p.x, p.y, fitted[i], p.pokemon.type_1, p.pokemon.type_2, p.pokemon.total, p.pokemon.hp, p.pokemon.attack, p.pokemon.defense, p.pokemon.sp_atk, p.pokemon.sp_def, p.pokemon.speed, p.pokemon.image_url || (p.pokemon.image_file_path ? "../" + p.pokemon.image_file_path : ""), p.pokemon.pokedex_number, pokemonRowIds?.get?.(p.pokemon) ?? -1]),
                marker: { ...residualMarker },
                hovertemplate: "%{text}<br>" + xName + ": %{x:"+(isStandardizedView || /^PC[1-6]$/.test(xName)?".2f":".0f")+"}<br>Fitted " + yName + ": %{customdata[2]:"+(isStandardizedView || /^PC[1-6]$/.test(yName)?".2f":".0f")+"}<br>Residual: %{y:.2f}<extra></extra>"
            },
            {
                type: "scatter", mode: "lines", name: "Zero residual",
                x: lineX, y: [0, 0], line: { color: "#f5d66f", dash: "dash", width: 1.5 },
                hoverinfo: "skip"
            }
        ];
        const commonLayout = {
            paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(8,18,31,0.25)",
            font: { family: "Manrope, sans-serif", color: "#c5d0de", size: 11 },
            margin: { l: 78, r: 30, t: 38, b: 18 },
            showlegend: false,
            hoverlabel: { bgcolor: "#152338", bordercolor: "#65d6d1", font: { color: "#f1f5fb" } },
            xaxis: { title: "", range: lineX, gridcolor: "#29394f", zeroline: false },
            yaxis: { gridcolor: "#29394f", zeroline: false, automargin: true }
        };
        const residualOriginal=document.getElementById("residual-original-chart");
        const residualVsX=document.getElementById("residual-vs-x-chart");
        return Promise.all([
            Plotly.newPlot(residualOriginal,topTraces,{...commonLayout,autosize:true,height:390,yaxis:{...commonLayout.yaxis,title:yName}},{responsive:true,displaylogo:false})
                .then(()=>initializePokemonHoverForChart("residual-original-chart")),
            Plotly.newPlot(residualVsX,bottomTraces,{...commonLayout,autosize:true,height:300,margin:{l:78,r:30,t:22,b:58},showlegend:false,
                xaxis:{...commonLayout.xaxis,title:xName},yaxis:{...commonLayout.yaxis,title:"Residual ("+yName+")"}},{responsive:true,displaylogo:false})
                .then(()=>initializePokemonHoverForChart("residual-vs-x-chart"))
        ]).then(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>{
            [residualOriginal,residualVsX].forEach(element=>Plotly.Plots.resize(element));resolve();
        }))));
        title = "Regression + Residuals";
        xTitle = xName;
        yTitle = yName;
        caption = "Toggle the vertical segments to see each observation residual. The lower plot shows residuals against the original X values.";
        document.getElementById("quantitative-chart-title").textContent = title;
        document.getElementById("quantitative-population").textContent = points.length.toLocaleString() + " Pokémon";
        document.getElementById("quantitative-chart-caption").textContent = caption;
        return;
    } else {
        traces.push({
            type: "scatter", mode: "markers", name: "Pokémon",
            x: xs, y: ys, text: points.map(p => p.name),
            marker: { color: points.map(p => palettes?.types?.[getDisplayType(p.pokemon)] || "#65d6d1"), size: 7, opacity: 0.68, line: { color: "#0c1422", width: 0.5 } },
            hovertemplate: "%{text}<br>" + xName + ": %{x:"+(isStandardizedView || /^PC[1-6]$/.test(xName)?".2f":".0f")+"}<br>" + yName + ": %{y:"+(isStandardizedView || /^PC[1-6]$/.test(yName)?".2f":".0f")+"}<extra></extra>"
        });
        title = yName + " vs " + xName;
        caption = "Each point is one Pokémon. This view is useful for inspecting the relationship, clusters, outliers, and possible nonlinear patterns.";
    }

    const layout = categoricalBaseLayout(xTitle, yTitle);
    layout.margin = { l: 78, r: 35, t: 25, b: 75 };
    layout.showlegend = true;
    layout.legend = { orientation: "h", y: -0.2, font: { color: "#c5d0de" } };
    document.getElementById("quantitative-chart-title").textContent = title;
    document.getElementById("quantitative-population").textContent = points.length.toLocaleString() + " Pokémon";
    document.getElementById("quantitative-chart-caption").textContent = caption;
    chart.style.display="block";
    chart.style.width="100%";
    chart.style.height="550px";
    chart.style.minHeight="550px";
    chart.parentElement.style.display="block";
    Plotly.purge(chart);
    chart.style.display="block";chart.style.position="relative";chart.style.width="100%";
    chart.style.height="550px";chart.style.minHeight="550px";
    chart.parentElement.style.display="block";chart.parentElement.style.width="100%";
    return new Promise((resolve,reject)=>requestAnimationFrame(()=>requestAnimationFrame(()=>{
        const width=Math.max(320,chart.getBoundingClientRect().width||chart.parentElement.getBoundingClientRect().width||800);
        Plotly.newPlot(chart,traces,{...layout,autosize:false,width,height:550,margin:{l:78,r:55,t:35,b:70}},{responsive:true,displaylogo:false})
            .then(()=>{Plotly.Plots.resize(chart);resolve();},reject);
    })));
}


function initializeSingleVariableExplorer() {
    const select = document.getElementById("single-variable-stat");
    if (!select) return;
    addQuantitativeStatOptions(select);
    select.value = "Total Stats";
    document.getElementById("single-variable-color-by")?.addEventListener("change", () => renderSingleVariableExplorer(getAnalysisPokemon(getFilteredPokemon())));
        select.addEventListener("change", () => renderSingleVariableExplorer(getAnalysisPokemon(getFilteredPokemon())));
    document.getElementById("single-variable-plot-type")?.addEventListener("change", () => renderSingleVariableExplorer(getAnalysisPokemon(getFilteredPokemon())));
}

function applySingleVariablePlotVisibility() {
    const selected = document.getElementById("single-variable-plot-type")?.value || "histogram";
    document.querySelectorAll("[data-single-plot]").forEach(panel => {
        panel.style.display = panel.dataset.singlePlot === selected ? "block" : "none";
    });
    const chartId = {histogram:"single-histogram-chart",dotplot:"single-dotplot-chart",boxplot:"single-boxplot-chart",violin:"single-violin-chart",qq:"single-qq-chart",pp:"single-pp-chart"}[selected];
    requestAnimationFrame(() => {
        const chart = chartId ? document.getElementById(chartId) : null;
        if (chart && chart._fullLayout) Plotly.Plots.resize(chart);
    });
}

function categoricalTypeBadgeHTML(value) {
    const type = String(value ?? "");
    if (!type || type === "None" || type === "Unknown") return type;
    const color = palettes?.types?.[type] || categoricalTypeBase(type);
    return '<span style="display:inline-block;padding:2px 7px;border-radius:4px;background-color:' + color + ';color:#fff;font-weight:800;border:1px solid rgba(255,255,255,.45);text-shadow:0 1px 2px rgba(0,0,0,.95),0 0 3px rgba(0,0,0,.8)">' + type.toUpperCase() + '</span>';
}
function attachCategoricalChartHover(chart, xKey, yKey) {
    if (!chart || !chart.on || chart._categoricalHoverInitialized) return;
    chart._categoricalHoverInitialized = true;
    const tooltip = document.createElement("div");
    tooltip.className = "categorical-hover-card";
    document.body.appendChild(tooltip);
    const appendCategory = (parent, key, value) => {
        const row = document.createElement("div");
        if (key === "type_1" || key === "type_2") {
            const badge = document.createElement("span");
            badge.className = "pokemon-type-badge";
            badge.textContent = String(value).toUpperCase();
            badge.style.backgroundColor = palettes?.types?.[value] || categoricalTypeBase(value);
            badge.style.color = "#ffffff";
            row.appendChild(badge);
        } else row.textContent = categoricalAxisLabel(key) + ": " + value;
        parent.appendChild(row);
    };
    chart.on("plotly_hover", event => {
        const point = event?.points?.[0], custom = point?.customdata;
        if (!Array.isArray(custom)) return;
        const [xValue, yValue, amount] = custom;
        const currentXKey = document.getElementById("categorical-x")?.value || xKey;
        const currentYKey = document.getElementById("categorical-y")?.value || yKey;
        tooltip.replaceChildren();
        appendCategory(tooltip, currentXKey, xValue);
        appendCategory(tooltip, currentYKey, yValue);
        const line = document.createElement("div");
        line.textContent = document.getElementById("categorical-metric")?.value === "row-percent"
            ? "Within X category: " + Number(amount).toFixed(1) + "%"
            : "Pokémon: " + Number(amount).toLocaleString();
        tooltip.appendChild(line);
        const pointer = event.event;
        if (pointer && Number.isFinite(pointer.clientX) && Number.isFinite(pointer.clientY)) {
            tooltip.style.left = Math.max(8, Math.min(pointer.clientX + 14, window.innerWidth - 235)) + "px";
            tooltip.style.top = Math.max(8, Math.min(pointer.clientY + 14, window.innerHeight - 100)) + "px";
        }
        tooltip.style.display = "block";
    });
    chart.on("plotly_unhover", () => { tooltip.style.display = "none"; });
}

function initializeSingleCategoricalExplorer() {
    const select = document.getElementById("single-categorical-field");
    if (!select) return;
    Object.entries(CATEGORICAL_FIELDS).forEach(([key, field]) => select.add(new Option(field.label, key)));
    select.value = "type_1";
    select.addEventListener("change", () => renderSingleCategoricalExplorer(getAnalysisPokemon(getFilteredPokemon())));
    document.getElementById("single-categorical-visualization")?.addEventListener("change", () => renderSingleCategoricalExplorer(getAnalysisPokemon(getFilteredPokemon())));
}

function renderSingleCategoricalExplorer(data) {
    const select = document.getElementById("single-categorical-field");
    const chart = document.getElementById("single-categorical-chart");
    if (!select || !chart || !window.Plotly || !data) return;
    const key = select.value;
    const label = CATEGORICAL_FIELDS[key].label;
    const values = data.map(pokemon => CATEGORICAL_FIELDS[key].get(pokemon) ?? "Unknown");
    const counts = new Map();
    values.forEach(value => counts.set(String(value), (counts.get(String(value)) || 0) + 1));
    const categories = categoricalSort(new Set(counts.keys()), key, data);
    const colors = categories.map((value, i) =>
        (key === "type_1" || key === "type_2") ? categoricalTypeBase(value) : CATEGORICAL_COLORS[i % CATEGORICAL_COLORS.length]
    );
    const visualization = document.getElementById("single-categorical-visualization")?.value || "bar";
    const categoryCounts = categories.map(value => counts.get(value));
    const customdata = categories.map(value => [value, counts.get(value)]);
    let trace;
    let extraTraces=[];
    if(visualization==="treemap"){
        trace={type:"treemap",labels:categories,parents:categories.map(()=>" "),values:categoryCounts,sort:false,
            marker:{colors,line:{color:"#0c1422",width:1}},customdata,textinfo:"label+value+percent root",hoverinfo:"none"};
    }else if(visualization==="lollipop"){
        trace={type:"scatter",mode:"markers",x:categories,y:categoryCounts,customdata,
            marker:{color:colors,size:12,line:{color:"#0c1422",width:1}},hoverinfo:"none"};
        extraTraces=[{type:"scatter",mode:"lines",x:categories.flatMap((category,i)=>[category,category,null]),
            y:categoryCounts.flatMap(count=>[0,count,null]),line:{color:"#71849b",width:2},hoverinfo:"skip",showlegend:false}];
    }else if(visualization==="pareto"){
        const total=categoryCounts.reduce((sum,value)=>sum+value,0)||1;
        const cumulative=categoryCounts.map((value,index)=>100*categoryCounts.slice(0,index+1).reduce((sum,count)=>sum+count,0)/total);
        trace={type:"bar",x:categories,y:categoryCounts,
            marker:{color:colors,line:{color:"#0c1422",width:1}},
            text:categoryCounts.map(String),textposition:"inside",insidetextanchor:"middle",
            textfont:{color:"#f8fafc",size:10},
            customdata:categories.map((category,index)=>[category,categoryCounts[index]]),hoverinfo:"none"};
        extraTraces=[{type:"scatter",mode:"lines+markers",x:categories,y:cumulative,yaxis:"y2",
            line:{color:"#f5d66f",width:3},marker:{size:7},customdata:categories.map((category,index)=>[category,categoryCounts[index]]),name:"Cumulative %",hovertemplate:"%{x}<br>Cumulative: %{y:.1f}%<extra></extra>"}];
    }else if(visualization==="donut"){
        trace={type:"pie",labels:categories,values:categoryCounts,hole:.48,sort:false,
            marker:{colors,line:{color:"#0c1422",width:1}},customdata,textinfo:"label+percent",textposition:"inside",hoverinfo:"none"};
    }else if(visualization==="horizontal"){
        trace={type:"bar",orientation:"h",y:categories,x:categoryCounts,
            marker:{color:colors,line:{color:"#0c1422",width:1}},
            text:categoryCounts.map(String),textposition:"inside",insidetextanchor:"middle",
            textfont:{color:"#f8fafc",size:10},customdata,hoverinfo:"none"};
    }else{
        trace={type:"bar",x:categories,y:categoryCounts,
            marker:{color:colors,line:{color:"#0c1422",width:1}},
            text:categoryCounts.map(String),textposition:"inside",insidetextanchor:"middle",
            textfont:{color:"#f8fafc",size:10},customdata,hoverinfo:"none"};
    }
    const visualizationLabel = ({donut:"Donut chart",horizontal:"Horizontal bar chart",bar:"Vertical bar chart",lollipop:"Lollipop chart",pareto:"Pareto chart",treemap:"Treemap"})[visualization] || "Category chart";
    document.getElementById("single-categorical-title").textContent = "Pokémon by " + label + " · " + visualizationLabel;
    document.getElementById("single-categorical-population").textContent = data.length.toLocaleString() + " Pokémon";
    document.getElementById("single-categorical-caption").textContent = ({
        donut:"Each slice shows the share of Pokémon in one "+label.toLowerCase()+" category.",
        treemap:"Rectangle area represents the number of Pokémon in each "+label.toLowerCase()+" category.",
        pareto:"Categories are ordered from most to least common; the line shows cumulative percentage.",
        lollipop:"Each marker shows the count for one category; stems connect counts to zero."
    })[visualization] || "Each bar counts Pokémon in one "+label.toLowerCase()+" category.";
    const chartLayout = visualization === "treemap" ? {
        ...categoricalBaseLayout("",""),margin:{l:12,r:12,t:12,b:12},showlegend:false
    } : visualization === "donut" ? {
        ...categoricalBaseLayout("", ""), margin: { l: 24, r: 24, t: 20, b: 24 },
        showlegend: true, legend: { orientation: "h", x: 0.5, xanchor: "center", y: -0.05, font: { color: "#c5d0de", size: 9 } }
    } : visualization === "horizontal" ? {
        ...categoricalBaseLayout("Pokémon count", label), margin: { l: 110, r: 24, t: 20, b: 48 },
        xaxis: { title: "Pokémon count", rangemode: "tozero", nticks: 7, tickformat: ",d", gridcolor: "#29394f" },
        yaxis: { title: label, type: "category", categoryorder: "array", categoryarray: [...categories].reverse(), automargin: true, gridcolor: "rgba(0,0,0,0)", tickfont: { color: "#f1f5fb" } }, showlegend: false
    } : visualization === "pareto" ? {
        ...categoricalBaseLayout(label,"Pokémon count"),margin:{l:72,r:68,t:20,b:105},
        xaxis:{title:label,type:"category",categoryorder:"array",categoryarray:categories,tickangle:-35,automargin:true,gridcolor:"#29394f"},
        yaxis:{title:"Pokémon count",rangemode:"tozero",gridcolor:"#29394f"},
        yaxis2:{title:"Cumulative %",overlaying:"y",side:"right",range:[0,100],ticksuffix:"%",showgrid:false},showlegend:false
    } : {
        ...categoricalBaseLayout(label, "Pokémon count"), margin: { l: 72, r: 20, t: 20, b: 105 },
        xaxis: { title: label, type: "category", categoryorder: "array", categoryarray: categories, tickangle: -35, automargin: true, gridcolor: "#29394f", tickfont: { color: "#f1f5fb" } },
        yaxis: { title: "Pokémon count", rangemode: "tozero", nticks: 7, tickformat: ",d", gridcolor: "#29394f" }, showlegend: false
    };
    Plotly.react(chart, [trace,...extraTraces], chartLayout, { responsive: true, displaylogo: false }).then(() => {
        if (chart._singleCategoricalHoverInitialized) return;
        chart._singleCategoricalHoverInitialized = true;
        const tooltip = document.createElement("div");
        tooltip.className = "categorical-hover-card";
        document.body.appendChild(tooltip);
        chart.on("plotly_hover", event => {
            const point = event?.points?.[0];
            if (!point) return;
            const category = String(point.customdata?.[0] ?? point.label ?? point.x ?? point.y ?? "");
            const count = Number(point.customdata?.[1] ?? point.value ?? point.y ?? point.x ?? 0);
            tooltip.replaceChildren();
            const currentKey = document.getElementById("single-categorical-field")?.value;
            if (currentKey === "type_1" || currentKey === "type_2") {
                const badge = document.createElement("span");
                badge.className = "pokemon-type-badge";
                badge.textContent = category.toUpperCase();
                badge.style.backgroundColor = palettes?.types?.[category] || categoricalTypeBase(category);
                badge.style.color = "#ffffff";
                tooltip.appendChild(badge);
            } else {
                const categoryLabel = document.createElement("strong");
                categoryLabel.textContent = category;
                tooltip.appendChild(categoryLabel);
            }
            const countLine = document.createElement("div");
            countLine.textContent = "Pokémon: " + count.toLocaleString();
            tooltip.appendChild(countLine);
            const pointer = event.event;
            if (pointer && Number.isFinite(pointer.clientX) && Number.isFinite(pointer.clientY)) {
                tooltip.style.left = Math.min(pointer.clientX + 14, window.innerWidth - 235) + "px";
                tooltip.style.top = Math.min(pointer.clientY + 14, window.innerHeight - 85) + "px";
            }
            tooltip.style.display = "block";
        });
        chart.on("plotly_unhover", () => { tooltip.style.display = "none"; });
    });
}

function standardNormalCdf(value) {
    const x = Math.abs(value) / Math.sqrt(2);
    const t = 1 / (1 + 0.3275911 * x);
    const erf = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return 0.5 * (1 + (value < 0 ? -erf : erf));
}

function renderSingleVariableExplorer(data) {
    ensurePca6x6Scores(data);
    const select = document.getElementById("single-variable-stat");
    const histogram = document.getElementById("single-histogram-chart");
    const qq = document.getElementById("single-qq-chart");
    const dot = document.getElementById("single-dotplot-chart");
    const pp = document.getElementById("single-pp-chart");
    if (!select || !histogram || !qq || !dot || !pp || !window.Plotly || !data) return;
    // Make the selected panel measurable before Plotly computes its initial size.
    applySingleVariablePlotVisibility();
    const stat = select.value, field = CATEGORICAL_STATS[stat];
    const colorMode = document.getElementById("single-variable-color-by")?.value || "type";
    const primary = document.getElementById("type-filter")?.value || "all";
    const secondary = document.getElementById("secondary-type-filter")?.value || "all";
    const colorMap = isQuantitativeColorMode(colorMode) ? null : getCategoryColorMap(colorMode, primary, secondary);
    const referenceStats = standardizationReference?.[stat] || calculateStandardization(pokemonData)[stat];
    const rawValues = data.map(pokemon => Number(pokemon[field])).filter(Number.isFinite);
    const displayValue = raw => isStandardizedView
        ? (raw - referenceStats.mean) / referenceStats.standardDeviation
        : raw;
    const observations = data.map((pokemon, index) => {
        const rawValue = Number(pokemon[field]);
        return {
            pokemon, rawValue, value: Number.isFinite(rawValue) ? displayValue(rawValue) : NaN,
            category: isQuantitativeColorMode(colorMode) ? null : getColorCategory(pokemon, colorMode, primary, secondary),
            colorValue: getQuantitativeColorValue(pokemon, colorMode), index
        };
    }).filter(item => Number.isFinite(item.value)).sort((a, b) => a.value - b.value);
    const values = observations.map(item => item.value), count = values.length;
    const statLabel = categoricalStatLabel(stat);
    const displayStatLabel = isStandardizedView ? statLabel + " (z-score)" : statLabel;
    document.getElementById("single-histogram-title").textContent = statLabel + " Histogram" + (isStandardizedView ? " · Z-scores" : "");
    document.getElementById("single-variable-population").textContent = count.toLocaleString() + " Pokémon";
    const base = {
        paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(8,18,31,0.25)",
        font: { family: "Manrope, sans-serif", color: "#c5d0de", size: 11 },
        margin: { l: 58, r: 18, t: 18, b: 58 },
        hoverlabel: { bgcolor: "#152338", bordercolor: "#65d6d1", font: { color: "#f1f5fb" } }
    };
    const config = { responsive: true, displaylogo: false };
    const emptyLayout = label => ({ ...base, annotations: [{ text: label, showarrow: false, x: 0.5, y: 0.5, xref: "paper", yref: "paper" }] });
    if (!count) {
        Promise.all([
            Plotly.react(histogram, [], { ...emptyLayout("No Pokémon match the active filters"), xaxis: { title: statLabel }, yaxis: { title: "Pokémon count" } }, config),
            Plotly.react(qq, [], { ...emptyLayout("No data"), xaxis: { title: "Theoretical normal quantiles" }, yaxis: { title: "Observed standardized quantiles" } }, config),
            Plotly.react(dot, [], { ...emptyLayout("No data"), xaxis: { title: statLabel }, yaxis: { title: "Pokémon count" } }, config),
            Plotly.react(document.getElementById("single-boxplot-chart"), [], emptyLayout("No data"), config),
            Plotly.react(document.getElementById("single-violin-chart"), [], emptyLayout("No data"), config),
            Plotly.react(pp, [], { ...emptyLayout("No data"), xaxis: { title: "Theoretical normal CDF" }, yaxis: { title: "Empirical CDF" } }, config)
        ]).then(applySingleVariablePlotVisibility);
        return;
    }
    const mean = values.reduce((sum, value) => sum + value, 0) / count;
    const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / count;
    const sd = Math.sqrt(variance) || 1;
    const showLines = true;
    const lineDefs = [
        {name:"Mean",color:"#f5d66f",positions:[mean],dash:"solid",width:2.4},
        {name:"1σ",color:"#65d6d1",positions:[mean-sd,mean+sd],dash:"dot",width:1.8},
        {name:"2σ",color:"#a78bfa",positions:[mean-2*sd,mean+2*sd],dash:"dot",width:1.8},
        {name:"3σ",color:"#f87171",positions:[mean-3*sd,mean+3*sd],dash:"dot",width:1.8}
    ];
    const referenceLines = (maxY, showLegend = true) => showLines ? lineDefs.map(def => ({
        type:"scatter",mode:"lines",name:def.name,
        x:def.positions.flatMap((v,i)=>i?[null,v,v]:[v,v]),
        y:def.positions.flatMap((_,i)=>i?[null,0,maxY]:[0,maxY]),
        line:{color:def.color,dash:def.dash,width:def.width},hoverinfo:"skip",connectgaps:false,showlegend:showLegend
    })) : [];

    const isPcaScore = /^PC[1-6]$/.test(String(stat));
    const binSize=(isStandardizedView||isPcaScore)?0.25:10,binStart=Math.floor(Math.min(...values)/binSize)*binSize;
    const binEnd=Math.ceil(Math.max(...values)/binSize)*binSize+binSize;
    const binCount=Math.max(1,Math.ceil((binEnd-binStart)/binSize));
    const centers=Array.from({length:binCount},(_,i)=>binStart+(i+0.5)*binSize);
    const counts=Array(binCount).fill(0);
    observations.forEach(item=>{const index=Math.min(binCount-1,Math.max(0,Math.floor((item.value-binStart)/binSize)));counts[index]++;});
    const histTrace={type:"bar",name:"Pokémon",showlegend:false,x:centers,y:counts,width:binSize*0.96,
        customdata:counts.map((value,i)=>[binStart+i*binSize,binStart+(i+1)*binSize,value]),
        marker:{color:"#65d6d1",line:{color:"#0c1422",width:0.7}},
        hovertemplate:statLabel+": [%{customdata[0]:"+(isStandardizedView||isPcaScore?".2f":".0f")+"}, %{customdata[1]:"+(isStandardizedView||isPcaScore?".2f":".0f")+"}]<br>Pokémon: %{customdata[2]}<extra></extra>"};
    const histMax=Math.max(1,...counts);
    const gaussianTrace=[];
    if(sd>0){
        const curveX=Array.from({length:121},(_,i)=>mean-3*sd+6*sd*i/120);
        const curveY=curveX.map(x=>count*binSize/(sd*Math.sqrt(2*Math.PI))*Math.exp(-.5*((x-mean)/sd)**2));
        gaussianTrace.push({type:"scatter",mode:"lines",name:"Gaussian Fit",x:curveX,y:curveY,line:{color:"#f5d66f",width:2,dash:"dot"},hovertemplate:"Gaussian fit: %{y:.1f}<extra></extra>"});
    }
    const histPromise=Plotly.react(histogram,[histTrace,...gaussianTrace,...referenceLines(histMax).reverse()],{
        ...base,barmode:"stack",xaxis:{title:displayStatLabel,gridcolor:"#29394f",tickmode:"auto",nticks:7,tickformat:(isStandardizedView||isPcaScore)?".2f":"d"},
        yaxis:{title:"Pokémon count",gridcolor:"#29394f",rangemode:"tozero"},
        showlegend:true,legend:{orientation:"h",y:-0.28,font:{size:9}}
    },config);

    const pointNames=observations.map(item=>item.pokemon.name||"Pokémon");
    const individualHoverData=observations.map(item=>[
        item.value,item.value,item.value,
        item.pokemon.type_1,item.pokemon.type_2,item.pokemon.total,item.pokemon.hp,item.pokemon.attack,item.pokemon.defense,
        item.pokemon.sp_atk,item.pokemon.sp_def,item.pokemon.speed,
        item.pokemon.image_url||(item.pokemon.image_file_path?"../"+item.pokemon.image_file_path:""),
        item.pokemon.pokedex_number,pokemonRowIds?.get?.(item.pokemon)??-1
    ]);
    const singleColorScale=isQuantitativeColorMode(colorMode)?getQuantitativeColorScale(colorMode):null;
    const singlePointColors=isQuantitativeColorMode(colorMode)
        ? observations.map(item=>item.colorValue)
        : observations.map(item=>getCategoryColor(item.category,colorMode,colorMap));
    const singleMarker = size => {
        const marker={color:singlePointColors,size,opacity:0.7,line:{color:"#0c1422",width:0.5}};
        if(isQuantitativeColorMode(colorMode)) Object.assign(marker,{cmin:singleColorScale.min,cmax:singleColorScale.max,colorscale:CONTINUOUS_COLOR_SCALE,showscale:true,colorbar:quantitativeColorbar(colorMode)});
        return marker;
    };
    const pointJitter = observations.map((_, index) =>
        ((index * 0.61803398875) % 1 - 0.5) * 0.42
    );
    const individualPointTrace = (size) => ({
        type:"scatter",mode:"markers",name:"Individual Pokémon",
        x:values,y:pointJitter,
        text:pointNames,customdata:individualHoverData,
        marker:singleMarker(size),hoverinfo:"none",showlegend:false
    });
    const boxPromise=Plotly.react(document.getElementById("single-boxplot-chart"),[
        {
            type:"box",name:statLabel,orientation:"h",x:values,y:values.map(() => 0),
            boxpoints:false,marker:{opacity:0},line:{color:"#65d6d1"},
            fillcolor:"rgba(101,214,209,0.22)",hoverinfo:"skip",showlegend:false
        },
        individualPointTrace(6)
    ],{...base,xaxis:{title:displayStatLabel,gridcolor:"#29394f",zeroline:false},
        yaxis:{title:"",range:[-0.5,0.5],showticklabels:false,showgrid:false,zeroline:false},
        showlegend:false,hovermode:"closest"},config)
        .then(()=>initializePokemonHoverForChart("single-boxplot-chart"));
    const violinPromise=Plotly.react(document.getElementById("single-violin-chart"),[
        {
            type:"violin",name:statLabel,orientation:"h",x:values,y:values.map(() => 0),
            points:false,box:{visible:true},meanline:{visible:true},
            marker:{opacity:0},line:{color:"#65d6d1"},
            fillcolor:"rgba(101,214,209,0.25)",hoverinfo:"skip",showlegend:false
        },
        individualPointTrace(5)
    ],{...base,xaxis:{title:displayStatLabel,gridcolor:"#29394f",zeroline:false,
            showspikes:true,spikemode:"across",spikesnap:"data",spikethickness:1,spikecolor:"#f5d66f"},
        yaxis:{title:"",range:[-0.5,0.5],showticklabels:false,showgrid:false,zeroline:false},
        showlegend:false,hovermode:"closest"},config)
        .then(()=>initializePokemonHoverForChart("single-violin-chart"));
    const theoretical=[],observed=[],n=Math.min(count,250);
    for(let i=0;i<n;i++){const p=(i+0.5)/n;theoretical.push(normalQuantile(p));observed.push((sampleQuantile(values,p)-mean)/sd);}
    const qqMin=Math.min(...theoretical,...observed),qqMax=Math.max(...theoretical,...observed);
    const qqSpan=qqMax-qqMin||1,qqRawStep=qqSpan/5,qqPower=Math.pow(10,Math.floor(Math.log10(qqRawStep)));
    const qqNorm=qqRawStep/qqPower,qqStep=(qqNorm<=1?1:qqNorm<=2?2:qqNorm<=2.5?2.5:qqNorm<=5?5:10)*qqPower;
    const qqStart=Math.floor(qqMin/qqStep)*qqStep,qqEnd=Math.ceil(qqMax/qqStep)*qqStep;
    const qqTicks=Array.from({length:Math.round((qqEnd-qqStart)/qqStep)+1},(_,i)=>Number((qqStart+i*qqStep).toPrecision(8)));
    const qqAxisTicks={range:[qqStart,qqEnd],tickmode:"array",tickvals:qqTicks,ticktext:qqTicks.map(v=>Number(v.toFixed(2)).toString()),gridcolor:"#29394f",zeroline:false};
    const qqPromise = Plotly.react(qq,[
        {type:"scatter",mode:"markers",name:"Sample quantiles",x:theoretical,y:observed,marker:{color:"#65d6d1",size:6,opacity:0.78},hovertemplate:"Theoretical normal quantile: %{x:.2f}<br>Observed standardized quantile: %{y:.2f}<extra></extra>"},
        {type:"scatter",mode:"lines",name:"Normal reference",x:[qqStart,qqEnd],y:[qqStart,qqEnd],line:{color:"#f5d66f",dash:"dash",width:2},hoverinfo:"skip"}
    ],{...base,xaxis:{...qqAxisTicks,title:"Theoretical standard-normal quantiles",constrain:"domain"},yaxis:{...qqAxisTicks,title:"Observed standardized quantiles",scaleanchor:"x",scaleratio:1,constrain:"domain"},showlegend:false},config);

    const dotStacks=new Map(),dotGroups=new Map();
    observations.forEach(item=>{
        // Stack observations in fixed half-unit intervals, anchored at zero.
        const stackKey=Math.floor(item.value/0.5),stack=dotStacks.get(stackKey)||0;
        dotStacks.set(stackKey,stack+1);
        const key=isQuantitativeColorMode(colorMode)?"Pokémon":item.category;
        if(!dotGroups.has(key))dotGroups.set(key,[]);
        dotGroups.get(key).push({item,x:(stackKey+0.5)*0.5,y:stack+1});
    });
    const maxStack=Math.max(1,...dotStacks.values());
    const dotPlotHeight=dot.clientHeight||510;
    // Match the marker diameter to one vertical stack interval so adjacent dots touch without overlapping.
    const dotMarkerSize=Math.max(2,Math.min(6,(dotPlotHeight-76)/(maxStack+0.3)*0.82));
    const dotTraces=[],colorScale=isQuantitativeColorMode(colorMode)?getQuantitativeColorScale(colorMode):null;
    for(const [category,points] of dotGroups){
        const trace={type:"scatter",mode:"markers",name:category,x:points.map(p=>p.x),y:points.map(p=>p.y),
            text:points.map(p=>p.item.pokemon.name||"Pokémon"),
            customdata:points.map(({item})=>[item.value,item.value,item.value,
                item.pokemon.type_1,item.pokemon.type_2,item.pokemon.total,item.pokemon.hp,item.pokemon.attack,item.pokemon.defense,
                item.pokemon.sp_atk,item.pokemon.sp_def,item.pokemon.speed,item.pokemon.image_url||(item.pokemon.image_file_path?"../"+item.pokemon.image_file_path:""),
                item.pokemon.pokedex_number,pokemonRowIds?.get?.(item.pokemon)??-1]),
            marker:{size:dotMarkerSize,symbol:"circle",opacity:0.92,line:{color:"#0c1422",width:0.65}},hoverinfo:"none",showlegend:false};
        if(isQuantitativeColorMode(colorMode)){
            trace.marker.color=points.map(p=>p.item.colorValue);trace.marker.cmin=colorScale.min;trace.marker.cmax=colorScale.max;
            trace.marker.colorscale=CONTINUOUS_COLOR_SCALE;trace.marker.showscale=true;trace.marker.colorbar=quantitativeColorbar(colorMode);
        }else trace.marker.color=getCategoryColor(category,colorMode,colorMap);
        dotTraces.push(trace);
    }
    const dotLegendTraces = [];
    const dotLegendRoot=document.getElementById("single-dotplot-color-legend");
    if(dotLegendRoot){
        dotLegendRoot.replaceChildren();
        if(!isQuantitativeColorMode(colorMode)){
            const heading=document.createElement("div");
            heading.className="type-legend-heading";
            heading.textContent="Point categories";
            const items=document.createElement("div");
            items.className="type-legend-items";
            const categories=["type","category:type_1","category:type_2"].includes(colorMode)?window.sortPokemonTypes(dotGroups.keys()):[...dotGroups.keys()].sort((a,b)=>a.localeCompare(b));
            const legendRows=categories.length>12?3:2;
            items.style.display="grid";
            items.style.gridTemplateColumns=`repeat(${Math.max(1,Math.ceil(categories.length/legendRows))},minmax(0,1fr))`;
            categories.forEach(category=>{
                const badge=document.createElement("span");
                badge.className="pokemon-type-badge color-category-badge";
                badge.textContent=category;
                badge.style.backgroundColor=getCategoryColor(category,colorMode,colorMap);
                items.appendChild(badge);
            });
            dotLegendRoot.append(heading,items);
        }
    }
    ["single-boxplot-color-legend","single-violin-color-legend"].forEach(id => {
        const root = document.getElementById(id);
        if (!root || !dotLegendRoot) return;
        root.replaceChildren(...[...dotLegendRoot.childNodes].map(node => node.cloneNode(true)));
    });
    const dotPromise=Plotly.react(dot,[...dotTraces,...dotLegendTraces],{
        ...base,xaxis:{title:displayStatLabel,gridcolor:"#29394f",tickmode:"linear",dtick:isStandardizedView?0.5:20,tickformat:isStandardizedView?".2f":"d"},
        yaxis:{
            title:"Pokémon count",visible:true,showgrid:true,gridcolor:"#29394f",zeroline:false,
            range:[0,Math.max(5.5,maxStack+0.8)],tickmode:"array",
            tickvals:Array.from({length:Math.floor(maxStack/5)+1},(_,i)=>i*5),
            ticktext:Array.from({length:Math.floor(maxStack/5)+1},(_,i)=>i*5).map(v=>v%10===0?String(v):"")
        },
        showlegend:false
    },config);
    Promise.all([histPromise,dotPromise]).then(()=>{
        initializePokemonHoverForChart("single-dotplot-chart");
    });

    const ppPoints=values.map((value,i)=>({theoretical:standardNormalCdf((value-mean)/sd),empirical:(i+0.5)/count})).sort((a,b)=>a.theoretical-b.theoretical);
    const ppTicks=[0,0.2,0.4,0.6,0.8,1],ppAxisTicks={range:[0,1],tickmode:"array",tickvals:ppTicks,ticktext:ppTicks.map(v=>v.toFixed(1)),gridcolor:"#29394f",zeroline:false};
    const ppPromise = Plotly.react(pp,[
        {type:"scatter",mode:"markers",name:"Observed CDF",x:ppPoints.map(p=>p.theoretical),y:ppPoints.map(p=>p.empirical),marker:{color:"#65d6d1",size:6,opacity:0.78},hovertemplate:"Theoretical normal CDF: %{x:.3f}<br>Empirical CDF: %{y:.3f}<extra></extra>"},
        {type:"scatter",mode:"lines",name:"Perfect agreement",x:[0,1],y:[0,1],line:{color:"#f5d66f",dash:"dash",width:2},hoverinfo:"skip"}
    ],{...base,xaxis:{...ppAxisTicks,title:"Theoretical normal CDF",constrain:"domain"},yaxis:{...ppAxisTicks,title:"Empirical CDF",scaleanchor:"x",scaleratio:1,constrain:"domain"},showlegend:false},config);
    Promise.all([histPromise,dotPromise,boxPromise,violinPromise,qqPromise,ppPromise]).then(applySingleVariablePlotVisibility);
}


function evolutionStageDisplayName(stage) {
    const value=Number(stage);
    return value===1?"Basic":Number.isFinite(value)&&value>=2?"Stage "+(value-1):"Unknown";
}
function populateColorBySelects() {
    const aliases=[["type","Pokémon Type"],["stage","Evolution Stage"],["legendary","Legendary Status"],["regional","Regional Variant"],["generation","Generation Introduced"],["type-count","Number of Types"]];
    const aliasKeys=new Set(["stage","legendary_status","regional_form","generation_introduced","number_of_types"]);
    const categorical=[...aliases,...Object.entries(CATEGORICAL_FIELDS).filter(([key])=>!aliasKeys.has(key)).map(([key,field])=>["category:"+key,field.label])];
    const quantitative=Object.keys(CATEGORICAL_STATS).map(label=>["stat:"+label,categoricalStatLabel(label)]);
    document.querySelectorAll('select[id="color-by"], select[id$="-color-by"]').forEach(select=>{
        const previous=select.value||"type";
        select.replaceChildren();
        const addGroup=(label,items)=>{const group=document.createElement("optgroup");group.label=label;items.forEach(([value,labelText])=>group.appendChild(new Option(labelText,value)));select.appendChild(group);};
        addGroup("Categorical",categorical);
        addGroup("Quantitative",quantitative);
        select.value=[...categorical,...quantitative].some(([value])=>value===previous)?previous:"type";
    });
}
function syncProfilePokemonOptions(data) {
    const sorted=[...pokemonData].sort((a,b)=>(Number(a.pokedex_number)||0)-(Number(b.pokedex_number)||0)||String(a.name).localeCompare(String(b.name)));
    const allowed=new Set(data||[]);
    const filtered=sorted.map((pokemon,index)=>({pokemon,index})).filter(item=>allowed.has(item.pokemon));
    [["single-profile-pokemon-select","Rayquaza"],["profile-pokemon-select","Kyogre"],["profile-pokemon-select-2","Groudon"]].forEach(([id,preferred])=>{
        const select=document.getElementById(id);if(!select)return;
        const previous=select.value;
        select.replaceChildren(...filtered.map(({pokemon,index})=>new Option("#"+String(pokemon.pokedex_number??"—").padStart(4,"0")+" · "+(pokemon.name||pokemon.pokemon_id||"Pokémon"),String(index))));
        if(filtered.some(item=>String(item.index)===previous))select.value=previous;
        else {const match=filtered.find(item=>String(item.pokemon.name||"").toLowerCase()===preferred.toLowerCase());select.value=String(match?.index??filtered[0]?.index??"");}
    });
}
function renderThreeVariablesExplorer(data) {
    const mode = document.getElementById("three-variable-visualization")?.value || "3d";
    const chart = document.getElementById("three-variable-chart");
    const facets = document.getElementById("facet-grid-panels");
    const title = document.querySelector("#three-variable-chart-title h3");
    const colorGroup = document.getElementById("three-variable-color-by")?.closest(".control-group");
    if (colorGroup) colorGroup.hidden = mode === "burger";
    if (mode === "facet") {
        if (chart) chart.style.display = "none";
        if (facets) { facets.hidden = false; facets.style.display = "grid"; }
        if (title) title.textContent = "Facet Grid";
        renderFacetGrid(data);
        return;
    }
    if (facets) { facets.hidden = true; facets.style.display = "none"; }
    if (chart) chart.style.display = "block";
    if (title) title.textContent = mode === "burger" ? "Burger Plot" : "3D Scatter";
    renderThreeDimensionalExplorer(data, mode);
}


function renderThreeDimensionalPcaExplorer(data, dimensions) {
    const chart = document.getElementById("three-variable-chart");
    if (!chart || !window.Plotly || data.length < 2) return;
    const selectedKeys = ["three-d-x", "three-d-y", "three-d-z"].map(id => document.getElementById(id)?.value || "");
    if (dimensions === 3 && selectedKeys.some(key => !key.startsWith("stat:"))) {
        return Plotly.react(chart, [], {
            paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(8,18,31,.25)", height: 650,
            annotations: [{ text: "The 3×3 subsystem PCA requires three quantitative variables. Select a numerical statistic for X, Y, and Z.", showarrow: false, x: .5, y: .5, xref: "paper", yref: "paper", font: { color: "#c5d0de", size: 14 } }]
        }, { responsive: true, displaylogo: false });
    }
    const statistics = calculateStandardization(data);
    let eigenpairs, explained, scores, modelLabel;
    if (dimensions === 3) {
        const fields = selectedKeys.map(key => key.slice(5));
        const rows = data.map(pokemon => fields.map(stat => getStandardizedValue(pokemon, stat, statistics)));
        const means = fields.map((_, index) => rows.reduce((sum, row) => sum + row[index], 0) / rows.length);
        const covariance = Array.from({ length: 3 }, (_, i) => Array.from({ length: 3 }, (_, j) =>
            rows.reduce((sum, row) => sum + (row[i] - means[i]) * (row[j] - means[j]), 0) / (rows.length - 1)
        ));
        eigenpairs = jacobiEigenDecomposition(covariance).slice(0, 3);
        const total = eigenpairs.reduce((sum, pair) => sum + Math.max(0, pair.value), 0);
        explained = eigenpairs.map(pair => total > 0 ? Math.max(0, pair.value) / total : 0);
        scores = rows.map(row => eigenpairs.map(pair =>
            row.reduce((sum, value, index) => sum + (value - means[index]) * pair.vector[index], 0)
        ));
        modelLabel = "PCA fitted to selected 3-stat subsystem (" + fields.join(", ") + ")";
    } else {
        const model = calculateGlobalPCA(data, statistics);
        if (!model || model.eigenpairs.length < 3) return;
        eigenpairs = model.eigenpairs.slice(0, 3);
        explained = model.explainedVariance.slice(0, 3);
        scores = data.map(pokemon => {
            const row = PCA_FEATURES.map(stat =>
                getStandardizedValue(pokemon, stat, statistics) - (model.coordinateMeans[stat] || 0)
            );
            return eigenpairs.map(pair => row.reduce((sum, value, index) => sum + value * pair.vector[index], 0));
        });
        modelLabel = "PCA fitted to all six base stats";
    }
    const colorMode = document.getElementById("three-variable-color-by")?.value || "type";
    const primary = document.getElementById("type-filter")?.value || "all";
    const secondary = document.getElementById("secondary-type-filter")?.value || "all";
    const quantitative = isQuantitativeColorMode(colorMode);
    const colorMap = quantitative ? null : getCategoryColorMap(colorMode, primary, secondary);
    const colorScale = quantitative ? getQuantitativeColorScale(colorMode) : null;
    const burgerMode = false;
    const colorLegend = document.getElementById("three-variable-color-legend");
    if (burgerMode) {
        if (colorLegend) colorLegend.replaceChildren();
    } else {
        renderExplorerColorLegend("three-variable-color-legend", data, colorMode, primary, secondary);
    }
    const customdata = data.map((pokemon, index) => [
        "PC1", scores[index][0], "PC2", scores[index][1], "PC3", scores[index][2],
        pokemon.type_1, pokemon.type_2, pokemon.total, pokemon.hp, pokemon.attack, pokemon.defense,
        pokemon.sp_atk, pokemon.sp_def, pokemon.speed,
        pokemon.image_url || (pokemon.image_file_path ? "../" + pokemon.image_file_path : ""),
        pokemon.pokedex_number, pokemonRowIds?.get?.(pokemon) ?? -1
    ]);
    const marker = { size: 4, opacity: .82, line: { color: "#0c1422", width: .35 } };
    if (quantitative) {
        marker.color = data.map(pokemon => getQuantitativeColorValue(pokemon, colorMode));
        marker.cmin = colorScale.min; marker.cmax = colorScale.max;
        marker.colorscale = CONTINUOUS_COLOR_SCALE; marker.showscale = true;
        marker.colorbar = quantitativeColorbar(colorMode);
    } else {
        marker.color = data.map(pokemon => getCategoryColor(getColorCategory(pokemon, colorMode, primary, secondary), colorMode, colorMap));
    }
    const trace = {
        type: "scatter3d", mode: "markers", name: "Pokémon",
        x: scores.map(row => row[0]), y: scores.map(row => row[1]), z: scores.map(row => row[2]),
        text: data.map(pokemon => pokemon.name || "Pokémon"), customdata, marker,
        hovertemplate: "<b>%{text}</b><br>PC1: %{x:.3f}<br>PC2: %{y:.3f}<br>PC3: %{z:.3f}<extra></extra>"
    };
    const axes = [0, 1, 2].map(index => ({
        title: "PC" + (index + 1) + " · " + (explained[index] * 100).toFixed(1) + "%",
        backgroundcolor: "rgba(8,18,31,.2)", gridcolor: "#34475e",
        zerolinecolor: "#52647a", color: "#c5d0de", showbackground: true
    }));
    const title = document.querySelector("#three-variable-chart-title h3");
    const population = document.getElementById("three-variable-population");
    const caption = document.getElementById("three-variable-caption");
    if (title) title.textContent = dimensions + "×" + dimensions + " PCA Projection";
    if (population) population.textContent = data.length.toLocaleString() + " Pokémon";
    if (caption) caption.textContent = modelLabel + ". The three displayed coordinates are PC1, PC2, and PC3; PCA is fit to standardized variables.";
    return Plotly.react(chart, [trace], {
        paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(8,18,31,.25)",
        font: { family: "Manrope,sans-serif", color: "#c5d0de", size: 10 },
        margin: { l: 0, r: 0, t: 30, b: 0 }, height: 650, showlegend: false,
        scene: { xaxis: axes[0], yaxis: axes[1], zaxis: axes[2], bgcolor: "rgba(8,18,31,.25)", camera: { eye: { x: 1.55, y: 1.55, z: 1.2 } } },
        hoverlabel: { bgcolor: "#152338", bordercolor: "#65d6d1", font: { color: "#f1f5fb" } }
    }, { responsive: true, displaylogo: false }).then(() => initializePokemonHoverForChart("three-variable-chart"));
}


function renderThreeDimensionalExplorer(data, mode = "3d") {
    const chart = document.getElementById("three-variable-chart");
    if (!chart || !window.Plotly || !data) return;
    const keys = ["three-d-x", "three-d-y", "three-d-z"].map(id => document.getElementById(id)?.value || "");
    const primary = document.getElementById("type-filter")?.value || "all";
    const secondary = document.getElementById("secondary-type-filter")?.value || "all";
    const axes = keys.map(key => {
        if (key.startsWith("stat:")) {
            const stat = key.slice(5);
            return { key, stat, label: explorerStatAxisLabel(stat), categorical: false, value: p => getExplorerStatValue(p, stat) };
        }
        const fieldKey = key.slice(9), field = CATEGORICAL_FIELDS[fieldKey];
        return { key, label: field?.label || fieldKey, categorical: true, fieldKey, field };
    });
    const categoryValue = (axis, pokemon) => axis.fieldKey === "stage"
        ? evolutionStageDisplayName(axis.field?.get(pokemon))
        : String(axis.field?.get(pokemon) ?? "Unknown");
    const axisData = axes.map(axis => {
        if (!axis.categorical) return { axis, values: null, index: null };
        const categories = categoricalSort(new Set(data.map(pokemon => categoryValue(axis, pokemon))), axis.fieldKey, data).map(String);
        return { axis, values: categories, index: new Map(categories.map((value, index) => [value, index])) };
    });
    const points = data.map(pokemon => ({
        pokemon,
        coords: axisData.map(({ axis, index }) => axis.categorical ? index?.get(categoryValue(axis, pokemon)) : axis.value(pokemon))
    })).filter(point => point.coords.every(Number.isFinite));
    const colorMode = document.getElementById("three-variable-color-by")?.value || "type";
    const quantitative = isQuantitativeColorMode(colorMode);
    const colorMap = quantitative ? null : getCategoryColorMap(colorMode, primary, secondary);
    const colorScale = quantitative ? getQuantitativeColorScale(colorMode) : null;
    const burgerMode = mode === "burger";
    const colorLegend = document.getElementById("three-variable-color-legend");
    if (burgerMode) {
        if (colorLegend) colorLegend.replaceChildren();
    } else {
        renderExplorerColorLegend("three-variable-color-legend", data, colorMode, primary, secondary);
    }
    const customdata = points.map(({ pokemon, coords }) => [
        ...axes.flatMap((axis, index) => [axis.label, axis.categorical ? categoryValue(axis, pokemon) : coords[index]]),
        pokemon.type_1, pokemon.type_2, pokemon.total, pokemon.hp, pokemon.attack, pokemon.defense,
        pokemon.sp_atk, pokemon.sp_def, pokemon.speed,
        pokemon.image_url || (pokemon.image_file_path ? "../" + pokemon.image_file_path : ""),
        pokemon.pokedex_number, pokemonRowIds?.get?.(pokemon) ?? -1
    ]);
    const marker = { size: 4, opacity: 0.82, line: { color: "#0c1422", width: 0.35 } };
    if (burgerMode) {
        const categoryColors = new Map((axisData[2].values || []).map((value, index) =>
            [String(value), CATEGORICAL_COLORS[index % CATEGORICAL_COLORS.length]]
        ));
        marker.color = points.map(point => categoryColors.get(categoryValue(axes[2], point.pokemon)) || "#65d6d1");
        marker.showscale = false;
    } else if (quantitative) {
        marker.color = points.map(point => getQuantitativeColorValue(point.pokemon, colorMode));
        marker.cmin = colorScale.min; marker.cmax = colorScale.max;
        marker.colorscale = CONTINUOUS_COLOR_SCALE; marker.showscale = true;
        marker.colorbar = quantitativeColorbar(colorMode);
    } else {
        marker.color = points.map(point => getCategoryColor(getColorCategory(point.pokemon, colorMode, primary, secondary), colorMode, colorMap));
    }
    const traces = [{
        type: "scatter3d", mode: "markers", name: "Pokémon", showlegend: false,
        x: points.map(point => point.coords[0]), y: points.map(point => point.coords[1]), z: points.map(point => point.coords[2]),
        text: points.map(point => point.pokemon.name || "Pokémon"), customdata, marker,
        hoverinfo: "none"
    }];
    const means = [0, 1, 2].map(index => points.length ? points.reduce((sum, point) => sum + point.coords[index], 0) / points.length : 0);
    const ranges = [0, 1, 2].map(index => {
        const values = points.map(point => point.coords[index]);
        const min = values.length ? Math.min(...values) : -1, max = values.length ? Math.max(...values) : 1;
        const pad = Math.max((max - min) * 0.06, 0.5);
        return [min - pad, max + pad];
    });
    const addLine = (name, direction, scale, dash, visible = true, color = "#f5d66f", legendId = "legend") => {
        const norm = Math.max(...direction.map((value, index) => Math.abs(value) / Math.max(ranges[index][1] - ranges[index][0], 1e-9)), 1e-9);
        const delta = direction.map((value, index) => value / norm * scale);
        traces.push({
            type: "scatter3d", mode: "lines", name,
            x: [means[0] - delta[0], means[0] + delta[0]],
            y: [means[1] - delta[1], means[1] + delta[1]],
            z: [means[2] - delta[2], means[2] + delta[2]],
            line: { color, width: 5, dash }, visible: visible ? true : "legendonly",
            hoverinfo: "skip", showlegend: !burgerMode, legend: legendId
        });
    };
    if (points.length >= 2) {
        const covariance = Array.from({ length: 3 }, (_, i) => Array.from({ length: 3 }, (_, j) =>
            points.reduce((sum, point) => sum + (point.coords[i] - means[i]) * (point.coords[j] - means[j]), 0) / Math.max(1, points.length - 1)
        ));
        addLine("3D line of best fit", jacobiEigenDecomposition(covariance)[0]?.vector || [1, 0, 0], 0.42, "solid", true, "#65d6d1");
    }
    ["X", "Y", "Z"].forEach((axisName, index) => {
        const direction = [0, 0, 0]; direction[index] = 1;
        addLine("Mean " + axisName + " (" + axes[index].label + ")", direction, 0.5, "dash", true, ["#f5d66f", "#f28062", "#8b79c6"][index]);
    });
    const selectedStats = axes.map(axis => axis.categorical ? null : axis.stat);
    const threeStatBase = selectedStats.every(Boolean) && selectedStats.every(stat => PCA_FEATURES.includes(stat));
    if (threeStatBase && points.length >= 2) {
        const stats = calculateStandardization(data);
        const rows = data.map(pokemon => selectedStats.map(stat => getStandardizedValue(pokemon, stat, stats)));
        const means3 = [0, 1, 2].map(index => rows.reduce((sum, row) => sum + row[index], 0) / rows.length);
        const covariance3 = Array.from({ length: 3 }, (_, i) => Array.from({ length: 3 }, (_, j) =>
            rows.reduce((sum, row) => sum + (row[i] - means3[i]) * (row[j] - means3[j]), 0) / Math.max(1, rows.length - 1)
        ));
        jacobiEigenDecomposition(covariance3).slice(0, 3).forEach((pair, index) => {
            const direction = pair.vector.map((value, axisIndex) => {
                const displaySd = Math.sqrt(points.reduce((sum, point) => sum + (point.coords[axisIndex] - means[axisIndex]) ** 2, 0) / Math.max(1, points.length - 1));
                return value * displaySd;
            });
            addLine("3×3 PCA · PC" + (index + 1), direction, 0.34, "solid", false, ["#65d6d1", "#f5d66f", "#f28062"][index], "legend2");
        });
        const sixStats = calculateStandardization(data);
        const sixModel = calculateGlobalPCA(data, sixStats);
        if (sixModel) sixModel.eigenpairs.slice(0, 6).forEach((pair, index) => {
            const direction = selectedStats.map((stat, axisIndex) => {
                const featureIndex = PCA_FEATURES.indexOf(stat);
                const displaySd = Math.sqrt(points.reduce((sum, point) => sum + (point.coords[axisIndex] - means[axisIndex]) ** 2, 0) / Math.max(1, points.length - 1));
                return pair.vector[featureIndex] * displaySd;
            });
            addLine("6×6 PCA · PC" + (index + 1), direction, 0.34, "solid", false, ["#8b79c6", "#65d6d1", "#f5d66f", "#f28062", "#74ec8f", "#cfba6e"][index], "legend3");
        });
    }
    const axisLayout = axisData.map(({ axis, values }) => {
        const config = { title: axis.label, backgroundcolor: "rgba(8,18,31,.2)", gridcolor: "#34475e", zerolinecolor: "#52647a", color: "#c5d0de", showbackground: true };
        if (axis.categorical) {
            config.tickmode = "array"; config.tickvals = values.map((_, index) => index);
            config.ticktext = values; config.range = [-0.5, Math.max(0.5, values.length - 0.5)];
        }
        return config;
    });
    const layout = {
        paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(8,18,31,.25)",
        font: { family: "Manrope,sans-serif", color: "#c5d0de", size: 10 },
        margin: { l: 0, r: 0, t: 30, b: 125 }, height: 700, showlegend: !burgerMode,
        legend: { orientation: "h", y: -0.04, x: 0.5, xanchor: "center", font: { size: 9 } },
        legend2: { orientation: "h", y: -0.14, x: 0.5, xanchor: "center", font: { size: 9 } },
        legend3: { orientation: "h", y: -0.24, x: 0.5, xanchor: "center", font: { size: 9 } },
        scene: { xaxis: axisLayout[0], yaxis: axisLayout[1], zaxis: axisLayout[2], bgcolor: "rgba(8,18,31,.25)", camera: { eye: { x: 1.55, y: 1.55, z: 1.2 } } },
        hoverlabel: { bgcolor: "#152338", bordercolor: "#65d6d1", font: { color: "#f1f5fb" } }
    };
    const title = document.querySelector("#three-variable-chart-title h3");
    const population = document.getElementById("three-variable-population");
    const caption = document.getElementById("three-variable-caption");
    if (title) title.textContent = (burgerMode ? "Burger Plot: " : "3D Scatter: ") + axes.map(axis => axis.label).join(" · ");
    if (population) population.textContent = points.length.toLocaleString() + " Pokémon";
    if (caption) caption.textContent = burgerMode
        ? "Each marker is one Pokémon. X and Y are quantitative; Z is categorical, with categories shown as evenly spaced levels. The solid line is the 3D best fit and dashed mean guides intersect at the center of mass."
        : "Each marker is one Pokémon. The solid line is the orthogonal 3D best fit; dashed mean guides intersect at the common center of mass. Legend row 2 toggles the 3×3 PCA vectors; row 3 toggles the 6×6 PCA vectors.";
    if (!points.length) layout.annotations = [{ text: "No Pokémon match the active filters", showarrow: false, x: .5, y: .5, xref: "paper", yref: "paper" }];
    return Plotly.react(chart, points.length ? traces : [], layout, { responsive: true, displaylogo: false })
        .then(() => initializePokemonHoverForChart("three-variable-chart"));
}


function initializeCategoricalExplorer() {
    populateColorBySelects();
    const plotSelect = document.getElementById("categorical-plot-type");
    const xSelect = document.getElementById("categorical-x");
    const ySelect = document.getElementById("categorical-y");
    const metricSelect = document.getElementById("categorical-metric");

    Object.entries(CATEGORICAL_FIELDS).forEach(([key, field]) => {
        xSelect.add(new Option(field.label, key));
    });
    Object.entries(CATEGORICAL_FIELDS).forEach(([key, field]) => {
        ySelect.add(new Option(field.label, key));
    });
    addQuantitativeStatOptions(ySelect, "stat:");

    // Start the categorical bubble matrix with the two Pokémon type axes.
    xSelect.value = "type_1";
    ySelect.value = "type_2";

    plotSelect.addEventListener("change", () => {
        categoricalPlotMode = plotSelect.value;
        syncCategoricalControls();
        renderCategoricalExplorer(getAnalysisPokemon(getFilteredPokemon()));
    });
    xSelect.addEventListener("change", () => renderCategoricalExplorer(getAnalysisPokemon(getFilteredPokemon())));
    ySelect.addEventListener("change", () => renderCategoricalExplorer(getAnalysisPokemon(getFilteredPokemon())));
    metricSelect.addEventListener("change", () => renderCategoricalExplorer(getAnalysisPokemon(getFilteredPokemon())));

    initializeMixedExplorer();
    initializeQuantitativeExplorer();
    initializeSingleVariableExplorer();
    initializePokemonProfile();
    initializeSinglePokemonProfile();
    initializeSingleCategoricalExplorer();
    initializeAdvancedPlotSections();
    syncCategoricalControls();
}

function syncCategoricalControls() {
    const xSelect = document.getElementById("categorical-x");
    const ySelect = document.getElementById("categorical-y");
    const yGroup = document.getElementById("categorical-y-group");
    const metricGroup = document.getElementById("categorical-metric-group");
    const note = document.getElementById("categorical-plot-note");
    const previousY = ySelect.value;
    const isNumericY = categoricalPlotMode === "beeswarm" || categoricalPlotMode === "box";

    ySelect.replaceChildren();
    if (isNumericY) {
        addQuantitativeStatOptions(ySelect, "stat:");
        ySelect.value = "stat:Total Stats";
        yGroup.querySelector("label").textContent = "Numeric Stat (Y)";
        metricGroup.hidden = true;
        note.textContent = categoricalPlotMode === "beeswarm"
            ? "Each dot is one Pokémon. Horizontal jitter helps separate points in the same category."
            : "Each box summarizes the distribution of the selected numeric stat within a category.";
    } else {
        Object.entries(CATEGORICAL_FIELDS).forEach(([key, field]) => ySelect.add(new Option(field.label, key)));
        yGroup.querySelector("label").textContent = "Y-Variable (Response)";
        if ([...ySelect.options].some(option => option.value === previousY)) ySelect.value = previousY;
        else if (ySelect.querySelector('option[value="stage"]')) ySelect.value = "stage";
        metricGroup.hidden = false;
        note.textContent = categoricalPlotMode === "bubble"
            ? "Each bubble represents the number of Pokémon in an X/Y category combination."
            : categoricalPlotMode === "heatmap"
                ? "Color intensity represents the number or within-X percentage of Pokémon in each category combination."
                : "Each bar compares the distribution of Y categories within an X category.";
    }
}

function categoricalValue(pokemon, key) {
    if (key.startsWith("stat:")) {
        const stat = key.slice(5);
        return Number(pokemon[CATEGORICAL_STATS[stat]]);
    }
    const field = CATEGORICAL_FIELDS[key];
    if (!field) return "Unknown";
    const value = field.get(pokemon);
    if (key === "stage") return evolutionStageDisplayName(value);
    return value === null || value === undefined || value === "" ? "Unknown" : String(value);
}

function categoricalSort(values, key, data) {
    if (["type", "type_1", "type_2"].includes(key)) return window.sortPokemonTypes(values);
    const field = CATEGORICAL_FIELDS[key];
    if (field?.order) {
        const ordered = field.order.map(String);
        return [...values].sort((a, b) => {
            const ai = ordered.indexOf(a), bi = ordered.indexOf(b);
            if (ai >= 0 && bi >= 0) return ai - bi;
            if (ai >= 0) return -1;
            if (bi >= 0) return 1;
            return a.localeCompare(b);
        });
    }
    const counts = new Map();
    values.forEach(value => counts.set(value, data.filter(p => categoricalValue(p, key) === value).length));
    if (field?.numericSort) return [...values].sort((a, b) => {
        const fractionDifference = parseFloat(a) - parseFloat(b);
        if (fractionDifference !== 0) return fractionDifference;
        const chainLength = value => {
            const match = String(value).match(/\((\d+)\/(\d+)\)/);
            return match ? Number(match[2]) : 0;
        };
        return chainLength(a) - chainLength(b);
    });
    return [...values].sort((a, b) => counts.get(b) - counts.get(a) || a.localeCompare(b));
}

function categoricalAxisLabel(key) {
    if (key.startsWith("stat:")) return key.slice(5);
    return CATEGORICAL_FIELDS[key]?.label || key;
}

function categoricalBaseLayout(xTitle, yTitle) {
    return {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,18,31,0.25)",
        font: { family: "Manrope, sans-serif", color: "#c5d0de", size: 11 },
        margin: { l: 72, r: 24, t: 18, b: 75 },
        xaxis: { title: { text: xTitle, standoff: 12 }, gridcolor: "#29394f", zerolinecolor: "#34475e", automargin: true },
        yaxis: { title: { text: yTitle, standoff: 12 }, gridcolor: "#29394f", zerolinecolor: "#34475e", automargin: true },
        legend: { orientation: "h", y: -0.2 },
        hoverlabel: { bgcolor: "#152338", bordercolor: "#65d6d1", font: { color: "#f1f5fb" } }
    };
}

function hexToHsl(hex) {
    const value = hex.replace("#", "");
    const r = parseInt(value.slice(0, 2), 16) / 255;
    const g = parseInt(value.slice(2, 4), 16) / 255;
    const b = parseInt(value.slice(4, 6), 16) / 255;
    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    const delta = max - min;
    let h = 0;
    let s = 0;
    const l = (max + min) / 2;
    if (delta !== 0) {
        s = delta / (1 - Math.abs(2 * l - 1));
        if (max === r) h = ((g - b) / delta) % 6;
        else if (max === g) h = (b - r) / delta + 2;
        else h = (r - g) / delta + 4;
        h *= 60;
        if (h < 0) h += 360;
    }
    return { h, s, l };
}

function hslToHex({ h, s, l }) {
    const chroma = (1 - Math.abs(2 * l - 1)) * s;
    const x = chroma * (1 - Math.abs((h / 60) % 2 - 1));
    const m = l - chroma / 2;
    let rgb;
    if (h < 60) rgb = [chroma, x, 0];
    else if (h < 120) rgb = [x, chroma, 0];
    else if (h < 180) rgb = [0, chroma, x];
    else if (h < 240) rgb = [0, x, chroma];
    else if (h < 300) rgb = [x, 0, chroma];
    else rgb = [chroma, 0, x];
    return "#" + rgb.map(channel => Math.round((channel + m) * 255).toString(16).padStart(2, "0")).join("");
}

function categoricalTypeBase(type) {
    const name = String(type ?? "").trim();
    if (!name || name === "None" || name === "Unknown") return "#777777";
    const types = palettes?.types || {};
    return types[name] || types[name.toLowerCase()] || Object.entries(types).find(([key]) => key.toLowerCase() === name.toLowerCase())?.[1] || "#888888";
}

function categoricalTypeColor(type, otherValue, otherValues) {
    const base = categoricalTypeBase(type);
    const hsl = hexToHsl(base);
    const index = Math.max(0, otherValues.indexOf(String(otherValue)));
    const steps = Math.max(1, otherValues.length - 1);
    const position = index / steps;
    // Preserve the type's hue while varying saturation and lightness by the other axis.
    return hslToHex({
        h: hsl.h,
        s: Math.min(1, hsl.s * (0.96 + position * 0.08)),
        l: Math.min(0.82, Math.max(0.24, hsl.l * (0.91 + position * 0.18)))
    });
}

function categoricalPairColor(xValue, yValue, xKey, yKey, xValues, yValues) {
    if (xKey === "type_1" || xKey === "type_2") {
        return categoricalTypeColor(xValue, yValue, yValues);
    }
    if (yKey === "type_1" || yKey === "type_2") {
        return categoricalTypeColor(yValue, xValue, xValues);
    }
    const yIndex = Math.max(0, yValues.indexOf(yValue));
    return CATEGORICAL_COLORS[yIndex % CATEGORICAL_COLORS.length];
}

function renderCategoricalExplorer(data) {
    ensurePca6x6Scores(data);
    const chart = document.getElementById("categorical-chart");
    if (!chart || !window.Plotly || !data) return;

    const xKey = document.getElementById("categorical-x").value;
    const yKey = document.getElementById("categorical-y").value;
    const metric = document.getElementById("categorical-metric").value;
    const mode = categoricalPlotMode;
    const xLabel = categoricalAxisLabel(xKey);
    const yLabel = categoricalAxisLabel(yKey);
    const title = document.getElementById("categorical-chart-title");
    const population = document.getElementById("categorical-population");
    population.textContent = data.length.toLocaleString() + " Pokémon";
    const traces = [];
    let layout;
    let caption = "";

    if (mode === "beeswarm" || mode === "box") {
        const statKey = yKey.startsWith("stat:") ? yKey.slice(5) : "Total Stats";
        const statField = CATEGORICAL_STATS[statKey];
        const xValues = categoricalSort(new Set(data.map(p => categoricalValue(p, xKey))), xKey, data);
        const colors = new Map(xValues.map((value, i) => [value, (xKey === "type_1" || xKey === "type_2") ? categoricalTypeBase(value) : CATEGORICAL_COLORS[i % CATEGORICAL_COLORS.length]]));
        if (mode === "box") {
            xValues.forEach(value => {
                const group = data.filter(p => categoricalValue(p, xKey) === value);
                const ys = group.map(p => Number(p[statField])).filter(Number.isFinite);
                if (!ys.length) return;
                traces.push({
                    type: "box", name: value, x: Array(ys.length).fill(value), y: ys,
                    boxpoints: "outliers", customdata: group.map(p => [Number(p[statField]), value, p.type_1, p.type_2, p.total, p.hp, p.attack, p.defense, p.sp_atk, p.sp_def, p.speed, p.image_url || (p.image_file_path ? "../" + p.image_file_path : ""), p.pokedex_number, pokemonRowIds?.get?.(p) ?? -1]), marker: { color: colors.get(value), size: 4 },
                    line: { color: colors.get(value) }, fillcolor: colors.get(value) + "44",
                    hovertemplate: (xKey === "type_1" || xKey === "type_2" ? categoricalTypeBadgeHTML(value) : "%{x}") + "<br>" + categoricalStatLabel(statKey) + ": %{y:.0f}<extra></extra>"
                });
            });
            title.textContent = categoricalStatLabel(statKey) + " Distribution by " + xLabel;
            caption = "Each box shows the median, quartiles, and spread; individual outliers are shown separately.";
        } else {
            const x = [], y = [], names = [], colorsForPoints = [];
            data.forEach((pokemon, index) => {
                const value = categoricalValue(pokemon, xKey);
                const stat = Number(pokemon[statField]);
                if (!Number.isFinite(stat)) return;
                const categoryIndex = xValues.indexOf(value);
                const offset = ((index * 0.61803398875) % 1 - 0.5) * 0.64;
                x.push(categoryIndex + offset);
                y.push(stat);
                names.push((pokemon.name || "Pokémon") + " · " + statKey + ": " + stat);
                colorsForPoints.push(colors.get(value));
            });
            traces.push({
                type: "scatter", mode: "markers", name: "Pokémon",
                x, y, text: names, customdata: hoverMetadata, hovertemplate: "%{text}<extra></extra>",
                marker: { color: colorsForPoints, size: 7, opacity: 0.68, line: { color: "#0c1422", width: 0.5 } }
            });
            title.textContent = categoricalStatLabel(statKey) + " by " + xLabel;
            caption = "Each dot is one Pokémon. A small deterministic horizontal offset separates observations within each category.";
        }
        layout = categoricalBaseLayout(xLabel, categoricalStatLabel(statKey));
        if (mode === "beeswarm") {
            layout.xaxis.tickmode = "array";
            layout.xaxis.tickvals = xValues.map((_, index) => index);
            layout.xaxis.ticktext = xValues;
            layout.xaxis.range = [-0.6, Math.max(0.6, xValues.length - 0.4)];
        } else {
            layout.xaxis.type = "category";
            layout.xaxis.categoryorder = "array";
            layout.xaxis.categoryarray = xValues;
        }
    } else {
        const xValues = categoricalSort(new Set(data.map(p => categoricalValue(p, xKey))), xKey, data);
        const yValues = categoricalSort(new Set(data.map(p => categoricalValue(p, yKey))), yKey, data);
        const dualTypeAxes = (xKey === "type_1" || xKey === "type_2")
            && (yKey === "type_1" || yKey === "type_2");
        const counts = new Map();
        data.forEach(pokemon => {
            const x = categoricalValue(pokemon, xKey);
            const y = categoricalValue(pokemon, yKey);
            const key = JSON.stringify([x, y]);
            counts.set(key, (counts.get(key) || 0) + 1);
        });
        const totalByX = new Map(xValues.map(x => [x, yValues.reduce((sum, y) => sum + (counts.get(JSON.stringify([x, y])) || 0), 0)]));
        const valueAt = (x, y) => {
            const count = counts.get(JSON.stringify([x, y])) || 0;
            return metric === "row-percent" && totalByX.get(x)
                ? count / totalByX.get(x) * 100
                : count;
        };
        const z = yValues.map(y => xValues.map(x => valueAt(x, y)));
        const valueLabel = metric === "row-percent" ? "Percentage within X category" : "Pokémon count";

        if (mode === "heatmap") {
            traces.push({
                type: "heatmap", x: xValues, y: yValues, z, customdata: yValues.map(y => xValues.map(x => [x, y, valueAt(x, y)])),
                colorscale: [[0, "#152338"], [0.5, "#247c91"], [1, "#65d6d1"]],
                colorbar: { title: metric === "row-percent" ? "%" : "Count", tickfont: { color: "#c5d0de" }, titlefont: { color: "#c5d0de" } },
                hoverinfo: "none"
            });
            title.textContent = categoricalAxisLabel(yKey) + " vs " + xLabel;
            caption = "Each cell is a category combination. Color encodes " + valueLabel.toLowerCase() + ".";
        } else if (mode === "stacked") {
            yValues.forEach((y, index) => {
                traces.push({
                    type: "bar", name: y, x: xValues,
                    y: xValues.map(x => valueAt(x, y)),
                    text: xValues.map(x => metric === "row-percent" ? valueAt(x, y).toFixed(1) + "%" : String(valueAt(x, y))),
                    textposition: "inside",
                    insidetextanchor: "middle",
                    textfont: { color: "#f8fafc", size: 9 },
                    customdata: xValues.map(x => [x, y, valueAt(x, y)]),
                    marker: { color: (yKey === "type_1" || yKey === "type_2") ? categoricalTypeBase(y) : CATEGORICAL_COLORS[index % CATEGORICAL_COLORS.length] },
                    hoverinfo: "none"
                });
            });
            title.textContent = categoricalAxisLabel(yKey) + " Composition by " + xLabel;
            layout = categoricalBaseLayout(xLabel, valueLabel);
            layout.barmode = "stack";
            layout.xaxis.categoryorder = "array";
            layout.xaxis.categoryarray = xValues;
            caption = "Each bar is an X category, subdivided by Y category. Choose counts or percentages within each X category.";
        } else {
            const xs = [], ys = [], sizes = [], labels = [], hover = [], pairColors = [];
            const xTypeColors = [], yTypeColors = [];
            xValues.forEach(x => yValues.forEach(y => {
                const count = counts.get(JSON.stringify([x, y])) || 0;
                if (!count) return;
                // Keep category names for labels/colors while using numeric positions
                // only for the two categorical axes in the type-by-type matrix.
                xs.push(dualTypeAxes ? xValues.indexOf(x) : x);
                ys.push(dualTypeAxes ? yValues.indexOf(y) : y);
                sizes.push(14 + Math.sqrt(count) * 5);
                labels.push(count.toLocaleString());
                pairColors.push(categoricalPairColor(x, y, xKey, yKey, xValues, yValues));
                if (dualTypeAxes) {
                    xTypeColors.push(categoricalTypeBase(x));
                    yTypeColors.push(categoricalTypeBase(y));
                }
                hover.push([x, y, count]);
            }));

            if (dualTypeAxes) {
                // Fill encodes the X-axis type; the contrasting outline encodes Y.
                traces.push({
                    type: "scatter", mode: "markers+text", x: xs, y: ys,
                    text: labels,
                    textposition: "middle center",
                    textfont: { color: "#ffffff", size: 9 },
                    marker: {
                        size: sizes,
                        color: xTypeColors,
                        opacity: 0.96,
                        line: { color: yTypeColors, width: 5 }
                    },
                    customdata: hover,
                    hoverinfo: "none",
                    name: xLabel + " fill / " + yLabel + " outline"
                });
                caption = "Bubble fill represents " + xLabel + "; the colored outline represents " + yLabel + ". Size and label show the Pokémon count.";
            } else {
                traces.push({
                    type: "scatter", mode: "markers+text", x: xs, y: ys,
                    text: sizes.map((_, i) => counts.get(JSON.stringify([xs[i], ys[i]])).toLocaleString()),
                    textposition: "middle center", textfont: { color: "#101827", size: 10 },
                    marker: { size: sizes, color: pairColors, opacity: 0.9, line: { color: "#e5edf7", width: 0.9 } },
                    customdata: hover, hoverinfo: "none", name: "Pokémon count"
                });
                caption = (xKey === "type_1" || xKey === "type_2" || yKey === "type_1" || yKey === "type_2")
                    ? "Bubble hue follows the Pokémon type palette. Saturation and brightness vary across the other axis; size and label show the Pokémon count."
                    : "Bubble colors distinguish Y categories. Bubble size and label show the Pokémon count.";
            }
            title.textContent = categoricalAxisLabel(yKey) + " vs " + xLabel;
        }
        if (!layout) layout = categoricalBaseLayout(xLabel, categoricalAxisLabel(yKey));
        layout.xaxis.type = "category";
        layout.xaxis.categoryorder = "array";
        layout.xaxis.categoryarray = xValues;
        if (mode === "stacked") {
            layout.yaxis.type = "linear";
        } else if (mode === "bubble" && dualTypeAxes) {
            // Numeric coordinates keep both type axes synchronized on every
            // variable change; tick labels provide the visible category names.
            layout.xaxis.type = "linear";
            layout.xaxis.tickmode = "array";
            layout.xaxis.tickvals = xValues.map((_, index) => index);
            layout.xaxis.ticktext = xValues;
            layout.xaxis.range = [-0.5, xValues.length - 0.5];
            delete layout.xaxis.categoryorder;
            delete layout.xaxis.categoryarray;

            layout.yaxis.type = "linear";
            layout.yaxis.tickmode = "array";
            layout.yaxis.tickvals = yValues.map((_, index) => index);
            layout.yaxis.ticktext = yValues;
            layout.yaxis.range = [-0.5, yValues.length - 0.5];
            delete layout.yaxis.categoryorder;
            delete layout.yaxis.categoryarray;
        } else {
            layout.yaxis.type = "category";
            layout.yaxis.categoryorder = "array";
            layout.yaxis.categoryarray = yValues;
        }
    }

    document.getElementById("categorical-chart-caption").textContent = caption;
    Plotly.react(chart, traces, layout, { responsive: true, displaylogo: false }).then(() => {
        attachCategoricalChartHover(chart, xKey, yKey);
    });
}


function initializeMixedExplorer() {
    const xSelect = document.getElementById("mixed-x");
    const ySelect = document.getElementById("mixed-y");
    const modeSelect = document.getElementById("mixed-plot-type");
    const colorSelect = document.getElementById("mixed-color-by");
    if (!xSelect || !ySelect || !modeSelect) return;

    Object.entries(CATEGORICAL_FIELDS).forEach(([key, field]) => xSelect.add(new Option(field.label, key)));
    addQuantitativeStatOptions(ySelect, "stat:");
    xSelect.value = "type_1";
    ySelect.value = "stat:Total Stats";
    [xSelect, ySelect, modeSelect, colorSelect].filter(Boolean).forEach(control => control.addEventListener("change", () => {
        renderMixedExplorer(getAnalysisPokemon(getFilteredPokemon()));
    }));
}

function renderMixedExplorer(data) {
    ensurePca6x6Scores(data);
    const chart=document.getElementById("mixed-chart");if(!chart||!window.Plotly||!data)return;
    const xKey=document.getElementById("mixed-x").value,statKey=document.getElementById("mixed-y").value.replace("stat:","");
    const statField=CATEGORICAL_STATS[statKey],mode=document.getElementById("mixed-plot-type").value;
    const colorMode=document.getElementById("mixed-color-by")?.value||"type",xLabel=categoricalAxisLabel(xKey);
    const xValues=categoricalSort(new Set(data.map(p=>categoricalValue(p,xKey))),xKey,data);
    const categoryColors=new Map(xValues.map((value,i)=>[value,(xKey==="type_1"||xKey==="type_2")?categoricalTypeBase(value):CATEGORICAL_COLORS[i%CATEGORICAL_COLORS.length]]));
    const quantitative=isQuantitativeColorMode(colorMode),colorScale=quantitative?getQuantitativeColorScale(colorMode):null;
    const primary=document.getElementById("type-filter")?.value||"all",secondary=document.getElementById("secondary-type-filter")?.value||"all";
    const colorMap=quantitative?null:getCategoryColorMap(colorMode,primary,secondary);
    const colorCategory=p=>getColorCategory(p,colorMode,primary,secondary);
    const traces=[],title=document.getElementById("mixed-chart-title");
    const metadata=p=>[p.type_1,p.type_2,p.total,p.hp,p.attack,p.defense,p.sp_atk,p.sp_def,p.speed,p.image_url||(p.image_file_path?"../"+p.image_file_path:""),p.pokedex_number,pokemonRowIds?.get?.(p)??-1];
    const displayStat=p=>getExplorerStatValue(p,statKey);
    const applyContinuousColor=marker=>{marker.colorscale=CONTINUOUS_COLOR_SCALE;marker.cmin=colorScale.min;marker.cmax=colorScale.max;marker.showscale=true;marker.colorbar=quantitativeColorbar(colorMode);};
    if(mode==="violin"){
        xValues.forEach(value=>{
            const group=data.filter(p=>categoricalValue(p,xKey)===value&&Number.isFinite(displayStat(p)));
            if(!group.length)return;
            traces.push({type:"violin",name:value,x:group.map(()=>value),y:group.map(displayStat),points:"all",jitter:0.28,pointpos:0,box:{visible:true},meanline:{visible:true},marker:{color:categoryColors.get(value),size:4,opacity:0.62},line:{color:categoryColors.get(value)},fillcolor:categoryColors.get(value)+"44",customdata:group.map(p=>[displayStat(p),value,...metadata(p)]),hoverinfo:"none",showlegend:true});
        });
        title.textContent=explorerStatAxisLabel(statKey)+" Distribution by "+xLabel;
    }else if(mode==="box"){
        xValues.forEach(value=>{
            const group=data.filter(p=>categoricalValue(p,xKey)===value&&Number.isFinite(Number(p[statField])));
            const ys=group.map(displayStat).filter(Number.isFinite).sort((a,b)=>a-b);if(!ys.length)return;
            const q1=sampleQuantile(ys,0.25),q3=sampleQuantile(ys,0.75),fence=1.5*(q3-q1);
            const outliers=group.filter(p=>displayStat(p)<q1-fence||displayStat(p)>q3+fence);
            const inliers=group.filter(p=>displayStat(p)>=q1-fence&&displayStat(p)<=q3+fence);
            traces.push({type:"box",name:value,x:Array(inliers.length).fill(value),y:inliers.map(displayStat),boxpoints:false,
                marker:{color:categoryColors.get(value),size:4},line:{color:categoryColors.get(value)},fillcolor:categoryColors.get(value)+"44",hoverinfo:"skip",showlegend:true});
            if(outliers.length){
                const outlierGroups=new Map();
                outliers.forEach(p=>{const key=quantitative?"Quantitative":colorCategory(p);if(!outlierGroups.has(key))outlierGroups.set(key,[]);outlierGroups.get(key).push(p);});
                outlierGroups.forEach((members,colorCategoryName)=>{
                    const marker={size:8,symbol:"circle-open",line:{color:quantitative?categoryColors.get(value):getCategoryColor(colorCategoryName,colorMode,colorMap),width:2}};
                    if(quantitative){marker.color=members.map(p=>getQuantitativeColorValue(p,colorMode));applyContinuousColor(marker);}
                    else marker.color=getCategoryColor(colorCategoryName,colorMode,colorMap);
                    traces.push({type:"scatter",mode:"markers",name:value+" · "+colorCategoryName+" outliers",x:members.map(()=>value),y:members.map(displayStat),
                        text:members.map(p=>p.name||"Pokémon"),customdata:members.map(p=>[displayStat(p),value,...metadata(p)]),marker,hoverinfo:"none",showlegend:false});
                });
            }
        });
        title.textContent=explorerStatAxisLabel(statKey)+" Distribution by "+xLabel;
    }else{
        const points=[];
        data.forEach((pokemon,index)=>{
            const category=categoricalValue(pokemon,xKey),stat=displayStat(pokemon),z=getQuantitativeColorValue(pokemon,colorMode);
            if(!Number.isFinite(stat)||(quantitative&&!Number.isFinite(z)))return;
            points.push({pokemon,category,stat,x:xValues.indexOf(category)+((index*0.61803398875)%1-0.5)*0.64,z,colorCategory:quantitative?null:colorCategory(pokemon)});
        });
        const makePointTrace=(name,members,markerColor)=>{
            const marker={size:7,opacity:0.72,line:{color:"#0c1422",width:0.5}};
            if(quantitative){marker.color=members.map(p=>p.z);applyContinuousColor(marker);}
            else marker.color=markerColor;
            traces.push({type:"scatter",mode:"markers",name,x:members.map(p=>p.x),y:members.map(p=>p.stat),
                text:members.map(p=>p.pokemon.name||"Pokémon"),customdata:members.map(p=>[p.stat,p.category,...metadata(p.pokemon)]),marker,hoverinfo:"none"});
        };
        if(quantitative) makePointTrace("Pokémon",points,null);
        else {
            const groups=new Map();
            points.forEach(point=>{if(!groups.has(point.colorCategory))groups.set(point.colorCategory,[]);groups.get(point.colorCategory).push(point);});
            groups.forEach((members,category)=>makePointTrace(category,members,getCategoryColor(category,colorMode,colorMap)));
        }
        title.textContent=explorerStatAxisLabel(statKey)+" by "+xLabel;
    }
    const layout=categoricalBaseLayout(xLabel,explorerStatAxisLabel(statKey));
    if(mode==="beeswarm"){layout.xaxis.type="linear";layout.xaxis.tickmode="array";layout.xaxis.tickvals=xValues.map((_,index)=>index);layout.xaxis.ticktext=xValues;layout.xaxis.range=[-0.6,Math.max(0.6,xValues.length-0.4)];}
    else{layout.xaxis.type="category";layout.xaxis.categoryorder="array";layout.xaxis.categoryarray=xValues;}
    layout.showlegend=!quantitative;
    document.getElementById("mixed-population").textContent=data.length.toLocaleString()+" Pokémon";
    document.getElementById("mixed-chart-caption").textContent=mode==="box"?"Boxes show the non-outlier range and quartiles. Outliers are plotted as separate individual Pokémon.":mode==="violin"?"Violin width shows the distribution density; embedded boxes show quartiles and individual Pokémon.":"Each dot is one Pokémon; hover a point to see its Pokémon card and category.";
    Plotly.react(chart,traces,layout,{responsive:true,displaylogo:false}).then(()=>initializePokemonHoverForChart("mixed-chart"));
}



function renderExplorerColorLegend(rootId, data, mode, primary, secondary) {
    const root = document.getElementById(rootId);
    if (!root) return;
    if (isQuantitativeColorMode(mode)) {
        const scale = getQuantitativeColorScale(mode);
        root.innerHTML = '<div class="continuous-color-legend"><div class="type-legend-heading">Color scale · ' +
            statDisplayLabel(mode.slice(5)) + '</div><div class="continuous-color-gradient"></div><div class="continuous-color-bounds"><span>' +
            scale.min + '</span><span>' + scale.max + '</span></div></div>';
        const gradient = root.querySelector(".continuous-color-gradient");
        gradient.style.background = "linear-gradient(90deg," + CONTINUOUS_COLOR_SCALE.map(stop => stop[1]).join(",") + ")";
        return;
    }
    const categories = [...new Set(data.map(p => getColorCategory(p, mode, primary, secondary)))].sort();
    const colorMap = getCategoryColorMap(mode, primary, secondary);
    root.replaceChildren();
    const heading = document.createElement("div");
    heading.className = "type-legend-heading";
    heading.textContent = "Point categories";
    const items = document.createElement("div");
    items.className = "type-legend-items";
    const legendRows = categories.length > 12 ? 3 : 2;
    items.style.display = "grid";
    items.style.gridTemplateColumns = `repeat(${Math.max(1, Math.ceil(categories.length / legendRows))}, minmax(0, 1fr))`;
    categories.forEach(category => {
        const badge = document.createElement("span");
        badge.className = "pokemon-type-badge color-category-badge";
        badge.textContent = String(category).toLowerCase().charAt(0).toUpperCase() + String(category).toLowerCase().slice(1);
        badge.style.backgroundColor = getCategoryColor(category, mode, colorMap);
        items.appendChild(badge);
    });
    root.append(heading, items);
}

function initializeAdvancedPlotSections() {
    initializeThreeVariablesExplorer();
    const pairColor = document.getElementById("pairplot-color-by");
    const pairVariableSet = document.getElementById("pairplot-variable-set");
    const pairVisualization = document.getElementById("pairplot-visualization");
    const pairXSet=document.getElementById("pairplot-x-variable-set");
    const pairYSet=document.getElementById("pairplot-y-variable-set");
    if (!pairColor || !pairVariableSet || !pairVisualization || !pairXSet || !pairYSet) return;
    pairXSet.value="base";
    pairYSet.value="Combined Attributes";
    [pairColor, pairVariableSet, pairVisualization,pairXSet,pairYSet].forEach(control => control.addEventListener("change", () =>
        renderPairplot(getAnalysisPokemon(getFilteredPokemon()))));
}


function configureThreeVariableAxes(mode) {
    const quantitative = Object.keys(QUANTITATIVE_STATS).map(name => ["stat:" + name, categoricalStatLabel(name)]);
    const categorical = Object.entries(CATEGORICAL_FIELDS).map(([key, field]) => ["category:" + key, field.label]);
    const facetMode = mode === "facet";
    const burgerMode = mode === "burger";
    ["three-d-x-label", "three-d-y-label", "three-d-z-label"].forEach((id, index) => {
        const label = document.getElementById(id);
        if (label) label.textContent = facetMode && index === 2 ? "Facet By" : ["X Variable", "Y Variable", "Z Variable"][index];
    });
    ["three-d-x", "three-d-y", "three-d-z"].forEach((id, index) => {
        const select = document.getElementById(id);
        if (!select) return;
        const previous = select.value;
        select.replaceChildren();
        const entries = facetMode
            ? (index < 2 ? [["Quantitative", quantitative]] : [["Categorical", categorical]])
            : burgerMode
                ? (index < 2 ? [["Quantitative", quantitative]] : [["Categorical", categorical]])
                : [["Quantitative", quantitative]];
        entries.forEach(([groupLabel, options]) => {
            const group = document.createElement("optgroup"); group.label = groupLabel;
            options.forEach(([value, label]) => group.appendChild(new Option(label, value)));
            select.appendChild(group);
        });
        const defaults = facetMode ? ["stat:Attack", "stat:Defense", "category:stage"]
            : burgerMode ? ["stat:Attack", "stat:Defense", "category:stage"]
            : ["stat:Attack", "stat:Defense", "stat:Speed"];
        select.value = [...select.options].some(option => option.value === previous) ? previous : defaults[index];
    });
}


function initializeThreeVariablesExplorer() {
    const visualization = document.getElementById("three-variable-visualization");
    const axes = ["three-d-x", "three-d-y", "three-d-z"].map(id => document.getElementById(id));
    const colorBy = document.getElementById("three-variable-color-by");
    if (!visualization || axes.some(axis => !axis)) return;
    const render = () => {
        if (activeExplorerPage === "three-variables-explorer") {
            renderThreeVariablesExplorer(getAnalysisPokemon(getFilteredPokemon()));
        }
    };
    configureThreeVariableAxes(visualization.value);
    visualization.addEventListener("change", () => {
        configureThreeVariableAxes(visualization.value);
        render();
    });
    axes.forEach(axis => axis.addEventListener("change", render));
    colorBy?.addEventListener("change", render);
}

function renderFacetGrid(data) {
    ensurePca6x6Scores(data);
    const root = document.getElementById("facet-grid-panels");
    if (!root || !window.Plotly || !data) return;
    const facetKey = document.getElementById("three-d-z").value.slice(9);
    const xKey = document.getElementById("three-d-x").value.slice(5);
    const yKey = document.getElementById("three-d-y").value.slice(5);
    const colorMode = document.getElementById("three-variable-color-by").value;
    const primary = document.getElementById("type-filter")?.value || "all";
    const secondary = document.getElementById("secondary-type-filter")?.value || "all";
    const quantitative = isQuantitativeColorMode(colorMode);
    const colorMap = quantitative ? null : getCategoryColorMap(colorMode, primary, secondary);
    const colorScale = quantitative ? getQuantitativeColorScale(colorMode) : null;
    const categories = categoricalSort(new Set(data.map(p => categoricalValue(p, facetKey))), facetKey, data);
    const valid = data.filter(p => Number.isFinite(getExplorerStatValue(p, xKey)) && Number.isFinite(getExplorerStatValue(p, yKey)));
    const xValues = valid.map(p => getExplorerStatValue(p,xKey)), yValues = valid.map(p => getExplorerStatValue(p,yKey));
    const xMin = Math.min(...xValues), xMax = Math.max(...xValues), yMin = Math.min(...yValues), yMax = Math.max(...yValues);
    const rawZeroInDisplay = stat => isStandardizedView
        ? (0 - standardizationReference[stat].mean) / standardizationReference[stat].standardDeviation
        : 0;
    const xIsPca = /^PC[1-6]$/.test(xKey), yIsPca = /^PC[1-6]$/.test(yKey);
    const tightRange = (min,max,isPca=false) => {
        if(min===max){const pad=isPca?Math.max(Math.abs(min)*0.02,0.005):Math.max(1,Math.abs(min)*0.02);return {range:[min-pad,max+pad],autorange:false};}
        return {range:[min,max],autorange:false};
    };
    const xAxisShared = {...tightRange(Math.min(xMin,rawZeroInDisplay(xKey)),xMax,xIsPca),nticks:7,tickformat:xIsPca?".2f":undefined};
    const yAxisShared = {...tightRange(Math.min(yMin,rawZeroInDisplay(yKey)),yMax,yIsPca),nticks:7,tickformat:yIsPca?".2f":undefined};
    renderExplorerColorLegend("three-variable-color-legend", data, colorMode, primary, secondary);
    root.replaceChildren();
    if (!categories.length || !valid.length) { root.textContent = "No Pokémon match the active filters."; return; }
    categories.forEach((category, index) => {
        const members = valid.filter(p => categoricalValue(p, facetKey) === category);
        const panel = document.createElement("article");
        panel.className = "facet-panel";
        const heading = document.createElement("h3"); heading.textContent = category;
        const count = document.createElement("span"); count.className = "facet-count";
        count.textContent = members.length.toLocaleString() + " Pokémon";
        const plot = document.createElement("div"); plot.className = "facet-chart"; plot.id = "facet-chart-" + index;
        panel.append(heading, count, plot); root.appendChild(panel);
        if (!members.length) return;
        const marker = { size: 5, opacity: 0.72, line: { color: "#0c1422", width: 0.4 } };
        if (quantitative) {
            marker.color = members.map(p => getQuantitativeColorValue(p, colorMode));
            marker.cmin = colorScale.min; marker.cmax = colorScale.max; marker.colorscale = CONTINUOUS_COLOR_SCALE;
            marker.showscale = index === 0; if (index === 0) marker.colorbar = quantitativeColorbar(colorMode);
        } else marker.color = members.map(p => getCategoryColor(getColorCategory(p, colorMode, primary, secondary), colorMode, colorMap));
        const memberX = members.map(p=>getExplorerStatValue(p,xKey));
        const memberY = members.map(p=>getExplorerStatValue(p,yKey));
        const meanX = memberX.reduce((sum,value)=>sum+value,0)/memberX.length;
        const meanY = memberY.reduce((sum,value)=>sum+value,0)/memberY.length;
        const covariance = memberX.reduce((sum,value,i)=>sum+(value-meanX)*(memberY[i]-meanY),0);
        const varianceX = memberX.reduce((sum,value)=>sum+(value-meanX)**2,0);
        const varianceY = memberY.reduce((sum,value)=>sum+(value-meanY)**2,0);
        const correlation = varianceX>0&&varianceY>0 ? covariance/Math.sqrt(varianceX*varianceY) : NaN;
        const slope = varianceX>0 ? covariance/varianceX : 0;
        const intercept = meanY-slope*meanX;
        const memberMinX = Math.min(...memberX), memberMaxX = Math.max(...memberX);
        count.textContent = members.length.toLocaleString() + " Pokémon";
        const fitTrace = {type:"scatter",mode:"lines",x:[memberMinX,memberMaxX],y:[intercept+slope*memberMinX,intercept+slope*memberMaxX],
            line:{color:"#f5d66f",width:2,dash:"dash"},hoverinfo:"skip",showlegend:false};
        const trace = {type:"scatter",mode:"markers",x:memberX,y:memberY,
            text:members.map(p=>p.name||"Pokémon"),
            customdata:members.map(p=>[explorerStatAxisLabel(xKey),explorerStatAxisLabel(yKey),getExplorerStatValue(p,xKey),getExplorerStatValue(p,yKey),
                p.type_1,p.type_2,p.total,p.hp,p.attack,p.defense,p.sp_atk,p.sp_def,p.speed,
                p.image_url||(p.image_file_path?"../"+p.image_file_path:""),p.pokedex_number,pokemonRowIds?.get?.(p)??-1]),
            marker,hoverinfo:"none"};
        Plotly.react(plot,varianceX>0?[trace,fitTrace]:[trace],{
            ...categoricalBaseLayout(explorerStatAxisLabel(xKey),explorerStatAxisLabel(yKey)),
            margin:{l:52,r:index===0&&quantitative?58:12,t:8,b:48},showlegend:false,
            xaxis:{title:explorerStatAxisLabel(xKey),gridcolor:"#29394f",...xAxisShared},
            yaxis:{title:explorerStatAxisLabel(yKey),gridcolor:"#29394f",...yAxisShared,...(isStandardizedView || xIsPca===yIsPca?{scaleanchor:"x",scaleratio:1}:{})},
            annotations:[{text:"r = "+(Number.isFinite(correlation)?correlation.toFixed(3):"—"),xref:"paper",yref:"paper",x:.97,y:.97,xanchor:"right",yanchor:"top",showarrow:false,bgcolor:"rgba(8,18,31,.82)",bordercolor:"#34475e",borderwidth:1,borderpad:4,font:{size:10,color:"#f1f5fb"}}]
        },{responsive:true,displaylogo:false}).then(()=>initializePokemonHoverForChart(plot.id));
    });
}

function resolveMultivariateStatSet(variableSet) {
    return variableSet === "base" ? ["HP","Attack","Defense","Sp. Atk","Sp. Def","Speed"]
        : variableSet === "PCA 6x6 Stats" ? Object.keys(PCA_6X6_STAT_FIELDS)
        : (CALCULATED_STAT_GROUPS[variableSet] || []).map(([label])=>label);
}

function renderCrossGroupMultivariate(data, visualization) {
    const chart=document.getElementById("pairplot-chart");
    const xStats=resolveMultivariateStatSet(document.getElementById("pairplot-x-variable-set")?.value||"base");
    const yStats=resolveMultivariateStatSet(document.getElementById("pairplot-y-variable-set")?.value||"Combined Attributes");
    const stats=[...xStats,...yStats];
    const uniqueStats=[...new Set(stats)];
    const valid=data.filter(p=>uniqueStats.every(stat=>Number.isFinite(getExplorerStatValue(p,stat))));
    const xValues=xStats.map(stat=>valid.map(p=>getExplorerStatValue(p,stat)));
    const yValues=yStats.map(stat=>valid.map(p=>getExplorerStatValue(p,stat)));
    const corr=(x,y)=>{
        const mx=x.reduce((a,b)=>a+b,0)/x.length,my=y.reduce((a,b)=>a+b,0)/y.length;
        const numerator=x.reduce((a,v,i)=>a+(v-mx)*(y[i]-my),0);
        const dx=Math.sqrt(x.reduce((a,v)=>a+(v-mx)**2,0)),dy=Math.sqrt(y.reduce((a,v)=>a+(v-my)**2,0));
        return dx&&dy?numerator/(dx*dy):0;
    };
    document.getElementById("pairplot-color-legend").replaceChildren();
    document.getElementById("pairplot-population").textContent=valid.length.toLocaleString()+" Pokémon · "+xStats.length+" X × "+yStats.length+" Y variables";
    if(!valid.length)return Plotly.react(chart,[],{annotations:[{text:"No Pokémon match the active filters",showarrow:false,x:.5,y:.5,xref:"paper",yref:"paper"}]});
    if(visualization==="cross-correlation"){
        const matrix=yValues.map(y=>xValues.map(x=>corr(x,y)));
        return Plotly.react(chart,[{type:"heatmap",x:xStats.map(explorerStatAxisLabel),y:yStats.map(explorerStatAxisLabel),z:matrix,zmin:-1,zmax:1,
            colorscale:[[0,"#3b82f6"],[.5,"#152338"],[1,"#ef4444"]],colorbar:{title:"Pearson r",tickfont:{color:"#c5d0de"}},
            text:matrix.map(row=>row.map(v=>v.toFixed(2))),texttemplate:"%{text}",textfont:{color:"#f1f5fb",size:11},
            hovertemplate:"%{y} × %{x}<br>r = %{z:.3f}<extra></extra>"}],
            {paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(8,18,31,.25)",font:{family:"Manrope,sans-serif",color:"#c5d0de",size:10},
             margin:{l:140,r:90,t:45,b:130},height:Math.max(620,yStats.length*100),xaxis:{side:"bottom",tickangle:-35},yaxis:{autorange:"reversed"}},
            {responsive:true,displaylogo:false});
    }
    if(visualization==="grouped-parallel"){
        const allValues=stats.flatMap(stat=>valid.map(p=>getExplorerStatValue(p,stat))).filter(Number.isFinite);
        const rawMin=Math.min(...allValues),rawMax=Math.max(...allValues);
        const span=rawMax-rawMin||1,rawStep=span/5,power=Math.pow(10,Math.floor(Math.log10(rawStep))),normalized=rawStep/power;
        const step=(normalized<=1?1:normalized<=2?2:normalized<=2.5?2.5:normalized<=5?5:10)*power;
        const sharedMin=Math.floor(rawMin/step)*step,sharedMax=Math.ceil(rawMax/step)*step||sharedMin+step;
        const sharedTicks=Array.from({length:Math.max(2,Math.round((sharedMax-sharedMin)/step)+1)},(_,i)=>Number((sharedMin+i*step).toPrecision(8)));
        const dimensions=stats.map((stat,index)=>{
            const values=valid.map(p=>getExplorerStatValue(p,stat));
            return {label:(index<xStats.length?"X · ":"Y · ")+explorerStatAxisLabel(stat),values,range:[sharedMin,sharedMax],tickvals:sharedTicks,ticktext:sharedTicks.map(v=>Number(v.toFixed(2)).toString())};
        });
        const mode=document.getElementById("pairplot-color-by").value;
        const primary=document.getElementById("type-filter")?.value||"all",secondary=document.getElementById("secondary-type-filter")?.value||"all";
        const line=valid.map(p=>isQuantitativeColorMode(mode)?getQuantitativeColorValue(p,mode):
            String(getColorCategory(p,mode,primary,secondary)||"Other").split("").reduce((sum,ch)=>sum+ch.charCodeAt(0),0)%17);
        return Plotly.react(chart,[{type:"parcoords",dimensions,line:{color:line,colorscale:CONTINUOUS_COLOR_SCALE,showscale:true,cmin:Math.min(...line),cmax:Math.max(...line)||1}}],
            {paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(8,18,31,.25)",font:{family:"Manrope,sans-serif",color:"#c5d0de",size:10},
             margin:{l:70,r:90,t:85,b:45},height:Math.max(600,stats.length*75),
             annotations:[{text:"X VARIABLE GROUP",xref:"paper",yref:"paper",x:.25,y:1.08,showarrow:false,font:{size:12,color:"#65d6d1"}},
                          {text:"Y VARIABLE GROUP",xref:"paper",yref:"paper",x:.75,y:1.08,showarrow:false,font:{size:12,color:"#f5d66f"}}]},
            {responsive:true,displaylogo:false});
    }
    const rows=yStats.length,cols=xStats.length,traces=[];
    const layout={paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(8,18,31,.25)",font:{family:"Manrope,sans-serif",color:"#c5d0de",size:9},
        margin:{l:85,r:35,t:65,b:80},showlegend:false,annotations:[]};
    const axisRef=(prefix,index)=>index===1?prefix:prefix+index;
    for(let row=0;row<rows;row++)for(let col=0;col<cols;col++){
        const index=row*cols+col+1,xRef=axisRef("x",index),yRef=axisRef("y",index);
        const xKey="xaxis"+(index===1?"":index),yKey="yaxis"+(index===1?"":index);
        const xv=xValues[col],yv=yValues[row],xmin=Math.min(...xv),xmax=Math.max(...xv),ymin=Math.min(...yv),ymax=Math.max(...yv);
        traces.push({type:"scatter",mode:"markers",x:xv,y:yv,text:valid.map(p=>p.name||"Pokémon"),
            marker:{size:4,opacity:.62,color:"#65d6d1",line:{color:"#0c1422",width:.3}},xaxis:xRef,yaxis:yRef,
            hovertemplate:"%{text}<br>"+explorerStatAxisLabel(xStats[col])+": %{x}<br>"+explorerStatAxisLabel(yStats[row])+": %{y}<extra></extra>"});
        layout[xKey]={domain:[col/cols+.015,(col+1)/cols-.015],range:[xmin,xmax===xmin?xmin+1:xmax],showgrid:true,gridcolor:"#29394f",tickfont:{size:8},showticklabels:true};
        layout[yKey]={domain:[1-(row+1)/rows+.02,1-row/rows-.02],range:[ymin,ymax===ymin?ymin+1:ymax],showgrid:true,gridcolor:"#29394f",tickfont:{size:8},showticklabels:true};
        if(row===rows-1)layout.annotations.push({text:explorerStatAxisLabel(xStats[col]),xref:"paper",yref:"paper",x:(col+.5)/cols,y:-.12,showarrow:false,font:{size:9}});
        if(col===0)layout.annotations.push({text:explorerStatAxisLabel(yStats[row]),xref:"paper",yref:"paper",x:-.07,y:1-(row+.5)/rows,textangle:-90,showarrow:false,font:{size:9}});
    }
    layout.height=Math.max(650,rows*230);
    return Plotly.react(chart,traces,layout,{responsive:true,displaylogo:false,modeBarButtonsToAdd:["select2d","lasso2d"]})
        .then(()=>initializePokemonHoverForChart("pairplot-chart"));
}

function renderPairplot(data) {
    ensurePca6x6Scores(data);
    const chart = document.getElementById("pairplot-chart");
    if (!chart || !window.Plotly || !data) return;
    const colorMode = document.getElementById("pairplot-color-by").value;
    const primary = document.getElementById("type-filter")?.value || "all";
    const secondary = document.getElementById("secondary-type-filter")?.value || "all";
    const quantitative = isQuantitativeColorMode(colorMode);
    const colorMap = quantitative ? null : getCategoryColorMap(colorMode, primary, secondary);
    const visualization = document.getElementById("pairplot-visualization")?.value || "pairplot";
    const crossMode=visualization.startsWith("cross-")||visualization==="grouped-parallel";
    document.querySelectorAll(".cross-group-control").forEach(control=>control.style.display=crossMode?"":"none");
    const standardSetControl=document.getElementById("pairplot-variable-set")?.closest(".control-group");
    if(standardSetControl)standardSetControl.style.display=crossMode?"none":"";
    if(crossMode)return renderCrossGroupMultivariate(data,visualization);
    const variableSet = document.getElementById("pairplot-variable-set")?.value || "base";
    const stats = variableSet === "base"
        ? ["HP","Attack","Defense","Sp. Atk","Sp. Def","Speed"]
        : variableSet === "PCA 6x6 Stats"
            ? Object.keys(PCA_6X6_STAT_FIELDS)
            : (CALCULATED_STAT_GROUPS[variableSet] || []).map(([label]) => label);
    const fields = stats.map(label=>CATEGORICAL_STATS[label]);
    const dimensionCount = stats.length;
    const valid = data.filter(p=>fields.every(field=>Number.isFinite(Number(p[field]))));
    const isPca6x6Set = variableSet === "PCA 6x6 Stats";
    const colorControl = document.getElementById("pairplot-color-by")?.closest(".control-group");
    if (colorControl) colorControl.style.display = ["pairplot","radar","grouped-parallel"].includes(visualization) ? "" : "none";
    const ranges = fields.map(field=>{
        const stat=Object.keys(CATEGORICAL_STATS).find(key=>CATEGORICAL_STATS[key]===field);
        const vals=valid.map(p=>getExplorerStatValue(p,stat)),min=Math.min(...vals),max=Math.max(...vals),span=max-min||1;
        const raw=span/5,power=Math.pow(10,Math.floor(Math.log10(raw))),n=raw/power;
        const step=(n<=1?1:n<=2?2:n<=2.5?2.5:n<=5?5:10)*power;
        const lo=Math.floor(min/step)*step,hi=Math.ceil(max/step)*step;
        const binSize=(isStandardizedView||isPca6x6Set)?0.25:10;
        const histogramStart=Math.floor(min/binSize)*binSize;
        const histogramEnd=Math.ceil(max/binSize)*binSize+binSize;
        const ticks=Array.from({length:Math.round((hi-lo)/step)+1},(_,i)=>Number((lo+i*step).toPrecision(8)));
        return {range:[Math.min(lo,histogramStart),Math.max(hi,histogramEnd)],exactRange:[min,max===min?max+0.25:max],histogramRange:[histogramStart,histogramEnd],tickvals:ticks,ticktext:ticks.map(v=>Number(v.toFixed(2)).toString()),dtick:step};
    });
    const histogramBinSize=(isStandardizedView||isPca6x6Set)?0.25:10;
    const histogramMaxCount=Math.max(1,...fields.map((field,index)=>{
        const values=valid.map(p=>getExplorerStatValue(p,stats[index]));
        const [start,end]=ranges[index].histogramRange;
        const bins=Array(Math.max(1,Math.ceil((end-start)/histogramBinSize))).fill(0);
        values.forEach(value=>bins[Math.min(bins.length-1,Math.max(0,Math.floor((value-start)/histogramBinSize)))]++);
        return Math.max(...bins);
    }));
    if (visualization !== "pairplot") {
        document.getElementById("pairplot-color-legend").replaceChildren();
        document.getElementById("pairplot-population").textContent=valid.length.toLocaleString()+" Pokémon · "+stats.length+" variables";
        if (!valid.length) return Plotly.react(chart,[],{annotations:[{text:"No Pokémon match the active filters",showarrow:false,x:.5,y:.5,xref:"paper",yref:"paper"}]});
        if (visualization === "radar") {
            renderExplorerColorLegend("pairplot-color-legend",valid,colorMode,primary,secondary);
            const groups=new Map();
            valid.forEach(p=>{
                const category=String(getColorCategory(p,colorMode,primary,secondary)||"Other");
                if(!groups.has(category))groups.set(category,[]);
                groups.get(category).push(p);
            });
            const entries=[...groups.entries()].sort((a,b)=>b[1].length-a[1].length).slice(0,12);
            const radarTraces=entries.map(([category,items],index)=>({
                type:"scatterpolar",name:category,theta:stats.map(explorerStatAxisLabel),
                r:stats.map(stat=>items.reduce((sum,p)=>sum+getExplorerStatValue(p,stat),0)/items.length),
                fill:"toself",opacity:.55,
                line:{color:quantitative?CATEGORICAL_COLORS[index%CATEGORICAL_COLORS.length]:getCategoryColor(category,colorMode,colorMap),width:2},
                hovertemplate:category+"<br>%{theta}: %{r:.2f}<extra></extra>"
            }));
            return Plotly.react(chart,radarTraces,{
                paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(8,18,31,.25)",
                font:{family:"Manrope,sans-serif",color:"#c5d0de",size:10},margin:{l:90,r:90,t:60,b:55},
                height:Math.max(620,stats.length*95),showlegend:true,
                legend:{orientation:"h",y:-.12,font:{size:9}},
                polar:{bgcolor:"rgba(8,18,31,.25)",radialaxis:{showline:true,gridcolor:"#34475e",tickfont:{size:8}},
                    angularaxis:{gridcolor:"#34475e",tickfont:{size:10}}},
                title:{text:"Mean "+(isStandardizedView?"standardized ":"")+"profile by "+colorMode,font:{size:13,color:"#f1f5fb"}}
            },{responsive:true,displaylogo:false});
        }
        if (visualization === "parallel") {
            const allValues=stats.flatMap(stat=>valid.map(p=>getExplorerStatValue(p,stat))).filter(Number.isFinite);
            const rawMin=Math.min(...allValues),rawMax=Math.max(...allValues);
            const span=rawMax-rawMin||1,rawStep=span/5,power=Math.pow(10,Math.floor(Math.log10(rawStep))),normalized=rawStep/power;
            const step=(normalized<=1?1:normalized<=2?2:normalized<=2.5?2.5:normalized<=5?5:10)*power;
            const sharedMin=Math.floor(rawMin/step)*step,sharedMax=Math.ceil(rawMax/step)*step||sharedMin+step;
            const sharedTicks=Array.from({length:Math.max(2,Math.round((sharedMax-sharedMin)/step)+1)},(_,i)=>Number((sharedMin+i*step).toPrecision(8)));
            const dimensions=stats.map(stat=>{
                const values=valid.map(p=>getExplorerStatValue(p,stat));
                return {label:explorerStatAxisLabel(stat),values,range:[sharedMin,sharedMax],tickvals:sharedTicks,ticktext:sharedTicks.map(v=>Number(v.toFixed(2)).toString())};
            });
            const lineValues=valid.map(p=>isQuantitativeColorMode(colorMode)?getQuantitativeColorValue(p,colorMode):String(getColorCategory(p,colorMode,primary,secondary)||"Other").split("").reduce((sum,ch)=>sum+ch.charCodeAt(0),0)%17);
            return Plotly.react(chart,[{type:"parcoords",dimensions:dimensions,line:{color:lineValues,colorscale:CONTINUOUS_COLOR_SCALE,showscale:true,cmin:Math.min(...lineValues),cmax:Math.max(...lineValues)||1}}],{paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(8,18,31,.25)",font:{family:"Manrope,sans-serif",color:"#c5d0de",size:10},margin:{l:70,r:90,t:45,b:45},height:Math.max(560,stats.length*90),title:{text:"Parallel Coordinates",font:{size:13,color:"#f1f5fb"}}},{responsive:true,displaylogo:false});
        }
        const matrix=stats.map(xStat=>stats.map(yStat=>{
            const x=valid.map(p=>getExplorerStatValue(p,xStat)),y=valid.map(p=>getExplorerStatValue(p,yStat));
            const mx=x.reduce((s,v)=>s+v,0)/x.length,my=y.reduce((s,v)=>s+v,0)/y.length;
            const numerator=x.reduce((s,v,k)=>s+(v-mx)*(y[k]-my),0);
            const dx=Math.sqrt(x.reduce((s,v)=>s+(v-mx)**2,0)),dy=Math.sqrt(y.reduce((s,v)=>s+(v-my)**2,0));
            return dx&&dy?numerator/(dx*dy):0;
        }));
        return Plotly.react(chart,[{type:"heatmap",x:stats.map(explorerStatAxisLabel),y:stats.map(explorerStatAxisLabel),z:matrix,zmin:-1,zmax:1,colorscale:[[0,"#3b82f6"],[0.5,"#152338"],[1,"#ef4444"]],colorbar:{title:"Pearson r",tickfont:{color:"#c5d0de"}},text:matrix.map(row=>row.map(v=>v.toFixed(2))),texttemplate:"%{text}",textfont:{color:"#f1f5fb",size:11},hovertemplate:"%{y} × %{x}<br>r = %{z:.3f}<extra></extra>"}],{paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(8,18,31,.25)",font:{family:"Manrope,sans-serif",color:"#c5d0de",size:10},margin:{l:130,r:90,t:45,b:130},height:Math.max(620,stats.length*105),xaxis:{side:"bottom",tickangle:-35},yaxis:{autorange:"reversed"}},{responsive:true,displaylogo:false});
    }
    renderExplorerColorLegend("pairplot-color-legend",valid,colorMode,primary,secondary);
    document.getElementById("pairplot-population").textContent=valid.length.toLocaleString()+" Pokémon · "+stats.length+" variables";
    chart.style.minHeight = Math.max(900, dimensionCount * 155) + "px";
    if(!valid.length){Plotly.react(chart,[],{annotations:[{text:"No Pokémon match the active filters",showarrow:false,x:.5,y:.5,xref:"paper",yref:"paper"}]});return;}
    const marker={size:3.5,opacity:.62,line:{color:"#0c1422",width:.25}};
    if(quantitative){
        const range=getQuantitativeColorScale(colorMode);
        marker.color=valid.map(p=>getQuantitativeColorValue(p,colorMode));marker.cmin=range.min;marker.cmax=range.max;
        marker.colorscale=CONTINUOUS_COLOR_SCALE;
        // The matching horizontal color scale is rendered above the matrix.
    } else marker.color=valid.map(p=>getCategoryColor(getColorCategory(p,colorMode,primary,secondary),colorMode,colorMap));
    const traces=[],layout={
        paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(8,18,31,0.25)",
        font:{family:"Manrope, sans-serif",color:"#c5d0de",size:9},
        margin:{l:82,r:82,t:82,b:72},showlegend:false,dragmode:"select",
        hoverlabel:{bgcolor:"#152338",bordercolor:"#65d6d1",font:{color:"#f1f5fb"}},
        annotations:[],
        grid:{rows:dimensionCount,columns:dimensionCount,pattern:"independent",roworder:"top to bottom"}
    };
    const axisId=(prefix,index)=>index===1?prefix:prefix+index;
    const axisRef=(prefix,index)=>index===1?prefix:prefix+index;
    for(let row=0;row<dimensionCount;row++){
        for(let col=0;col<dimensionCount;col++){
            const index=row*dimensionCount+col+1, xRef=axisRef("x",index), yRef=axisRef("y",index);
            const xKey="xaxis"+(index===1?"":index), yKey="yaxis"+(index===1?"":index);
            const xDomain=[col/dimensionCount+0.012,(col+1)/dimensionCount-0.012], yDomain=[1-(row+1)/dimensionCount+0.012,1-row/dimensionCount-0.012];
            const diagonal=row===col;
            if(diagonal){
                const vals=valid.map(p=>getExplorerStatValue(p,stats[col]));
                const lo=Math.min(...vals),hi=Math.max(...vals),binSize=(isStandardizedView||isPca6x6Set)?0.25:10;
                const binStart=Math.floor(lo/binSize)*binSize;
                const binEnd=Math.ceil(hi/binSize)*binSize+binSize;
                const binCount=Math.max(1,Math.ceil((binEnd-binStart)/binSize));
                const binCounts=Array(binCount).fill(0);
                vals.forEach(v=>binCounts[Math.min(binCount-1,Math.max(0,Math.floor((v-binStart)/binSize)))]++);
                const binCenters=binCounts.map((_,i)=>binStart+(i+0.5)*binSize);
                const binMeta=binCounts.map((amount,i)=>[binStart+i*binSize,binStart+(i+1)*binSize,amount]);
                traces.push({type:"bar",x:binCenters,y:binCounts,width:binSize*.94,customdata:binMeta,
                    marker:{color:"#65d6d1",line:{color:"#0c1422",width:.5}},opacity:.82,xaxis:xRef,yaxis:yRef,
                    hovertemplate:stats[col]+": [%{customdata[0]:"+(isStandardizedView?".2f":".0f")+"}, %{customdata[1]:"+(isStandardizedView?".2f":".0f")+"}]<br>Pokémon: %{customdata[2]}<extra></extra>"});
            }else{
                const xValues=valid.map(p=>getExplorerStatValue(p,stats[col]));
                const yValues=valid.map(p=>getExplorerStatValue(p,stats[row]));
                const n=xValues.length;
                const meanX=xValues.reduce((sum,value)=>sum+value,0)/n;
                const meanY=yValues.reduce((sum,value)=>sum+value,0)/n;
                const covariance=xValues.reduce((sum,value,i)=>sum+(value-meanX)*(yValues[i]-meanY),0);
                const varianceX=xValues.reduce((sum,value)=>sum+(value-meanX)**2,0);
                const varianceY=yValues.reduce((sum,value)=>sum+(value-meanY)**2,0);
                const r=varianceX>0&&varianceY>0?covariance/Math.sqrt(varianceX*varianceY):NaN;
                const slope=varianceX>0?covariance/varianceX:0;
                const intercept=meanY-slope*meanX;
                const xMin=Math.min(...xValues),xMax=Math.max(...xValues),yMin=Math.min(...yValues),yMax=Math.max(...yValues);
                const lineX=xMin===xMax?[xMin-0.5,xMax+0.5]:[xMin,xMax];
                traces.push({type:"scatter",mode:"markers",x:xValues,y:yValues,
                    text:valid.map(p=>p.name||"Pokémon"),
                    customdata:valid.map((p,i)=>[explorerStatAxisLabel(stats[col]),explorerStatAxisLabel(stats[row]),xValues[i],yValues[i],
                        p.type_1,p.type_2,p.total,p.hp,p.attack,p.defense,p.sp_atk,p.sp_def,p.speed,
                        p.image_url||(p.image_file_path?"../"+p.image_file_path:""),p.pokedex_number,pokemonRowIds?.get?.(p)??-1]),
                    marker:{...marker},xaxis:xRef,yaxis:yRef,hoverinfo:"none"});
                traces.push({type:"scatter",mode:"lines",x:[meanX,meanX],y:[yMin,yMax],xaxis:xRef,yaxis:yRef,
                    line:{color:"#F87171",width:1.2,dash:"dot"},hoverinfo:"skip",showlegend:false});
                traces.push({type:"scatter",mode:"lines",x:[xMin,xMax],y:[meanY,meanY],xaxis:xRef,yaxis:yRef,
                    line:{color:"#FB923C",width:1.2,dash:"dot"},hoverinfo:"skip",showlegend:false});
                traces.push({type:"scatter",mode:"lines",x:lineX,y:lineX.map(x=>intercept+slope*x),xaxis:xRef,yaxis:yRef,
                    line:{color:"#F5D66F",width:1.5},hoverinfo:"skip",showlegend:false});
                layout.annotations.push({text:"r = "+(Number.isFinite(r)?r.toFixed(3):"—"),xref:xRef+" domain",yref:yRef+" domain",
                    x:0.97,y:0.96,xanchor:"right",yanchor:"top",showarrow:false,
                    bgcolor:"rgba(8,18,31,.82)",bordercolor:"#34475e",borderwidth:1,borderpad:3,font:{size:8,color:"#f1f5fb"}});
            }
            const xAxis={domain:xDomain,range:diagonal?ranges[col].histogramRange:(isPca6x6Set?ranges[col].exactRange:ranges[col].range),...(isPca6x6Set&&!diagonal?{autorange:false,tickmode:"auto"}:{tickmode:"array",tickvals:ranges[col].tickvals,ticktext:ranges[col].ticktext}),
                showgrid:true,gridcolor:"#29394f",zeroline:false,showticklabels:true,tickfont:{size:8},automargin:false,side:"bottom"};
            const yAxis={domain:yDomain,...(diagonal?{range:[0,histogramMaxCount*1.08],rangemode:"tozero"}:{range:isPca6x6Set?ranges[row].exactRange:ranges[row].range}),showgrid:true,gridcolor:"#29394f",zeroline:false,
                showticklabels:true,tickfont:{size:8},automargin:false};
            if(!isPca6x6Set&&row>0)xAxis.matches=axisRef("x",col+1);
            if(!isPca6x6Set&&col>0&&!diagonal&&row>0)yAxis.matches=axisRef("y",row*dimensionCount+1);
            if(!diagonal&&!isPca6x6Set){yAxis.tickmode="array";yAxis.tickvals=ranges[row].tickvals;yAxis.ticktext=ranges[row].ticktext;}
            if(row===dimensionCount-1)xAxis.title={text:explorerStatAxisLabel(stats[col]),font:{size:9},standoff:8};
            if(row===0)layout.annotations.push({text:explorerStatAxisLabel(stats[col]),xref:"paper",yref:"paper",
                x:(xDomain[0]+xDomain[1])/2,y:yDomain[1]+0.018,xanchor:"center",yanchor:"bottom",showarrow:false,font:{size:9,color:"#c5d0de"}});

            layout[xKey]=xAxis;layout[yKey]=yAxis;
        }
    }
    for(let row=0;row<dimensionCount;row++){
        const center=1-(row+0.5)/dimensionCount;
        layout.annotations.push(
            {text:stats[row],xref:"paper",yref:"paper",x:-0.035,y:center,textangle:-90,showarrow:false,xanchor:"center",yanchor:"middle",font:{size:9,color:"#c5d0de"}},
            {text:stats[row],xref:"paper",yref:"paper",x:1.035,y:center,textangle:90,showarrow:false,xanchor:"center",yanchor:"middle",font:{size:9,color:"#c5d0de"}}
        );
    }
    Plotly.react(chart,traces,layout,{responsive:true,displaylogo:false,modeBarButtonsToAdd:["select2d","lasso2d"]})
        .then(()=>initializePokemonHoverForChart("pairplot-chart"));
}


function syncProfileMetricMode(){
    [["single-profile-view","single-pokemon-explorer"],["comparison-profile-view","pokemon-profile-explorer"]].forEach(([selectId,sectionId])=>{
        const select=document.getElementById(selectId),section=document.getElementById(sectionId);
        if(!select||!section)return;
        const mode=select.value||"radar";
        section.querySelectorAll("[data-profile-view]").forEach(panel=>{panel.style.display=panel.dataset.profileView===mode?"block":"none";});
        section.querySelectorAll(".profile-chart").forEach(chart=>{if(chart._fullLayout&&window.Plotly?.Plots)Plotly.Plots.resize(chart);});
    });
}
function initializePokemonProfile(){
    const first=document.getElementById("profile-pokemon-select");
    const second=document.getElementById("profile-pokemon-select-2");
    if(!first||!second)return;
    document.getElementById("comparison-profile-view")?.addEventListener("change",()=>{syncProfileMetricMode();renderPokemonProfile(getAnalysisPokemon(getFilteredPokemon()));});
    const sorted=[...pokemonData].sort((a,b)=>(Number(a.pokedex_number)||0)-(Number(b.pokedex_number)||0)||String(a.name).localeCompare(String(b.name)));
    const options=sorted.map((p,i)=>new Option("#"+String(p.pokedex_number??"—").padStart(4,"0")+" · "+(p.name||p.pokemon_id||"Pokémon"),String(i)));
    first.replaceChildren(...options.map(o=>o.cloneNode(true)));
    second.replaceChildren(...options.map(o=>o.cloneNode(true)));
    const indexOfName=name=>sorted.findIndex(p=>String(p.name||"").toLowerCase()===name.toLowerCase());
    first.value=String(Math.max(0,indexOfName("Kyogre")));
    second.value=String(Math.max(0,indexOfName("Groudon")));
    first.addEventListener("change",()=>renderPokemonProfile(getAnalysisPokemon(getFilteredPokemon())));
    second.addEventListener("change",()=>renderPokemonProfile(getAnalysisPokemon(getFilteredPokemon())));
    renderPokemonProfile();
}
function renderPokemonProfile(data){
    const first=document.getElementById("profile-pokemon-select"),second=document.getElementById("profile-pokemon-select-2");
    if(!first||!second||!window.Plotly||!pokemonData.length)return;
    const sorted=[...pokemonData].sort((a,b)=>(Number(a.pokedex_number)||0)-(Number(b.pokedex_number)||0)||String(a.name).localeCompare(String(b.name)));
    const pokemon1=sorted[Number(first.value)||0],pokemon2=sorted[Number(second.value)||0];
    if(!pokemon1||!pokemon2)return;
    const keys=["hp","attack","defense","sp_atk","sp_def","speed"],labels=["HP","Attack","Defense","Sp. Atk","Sp. Def","Speed"];
    const subsetData=data||getAnalysisPokemon(getFilteredPokemon());
    const referenceData=standardizationMethod==="full"?pokemonData:(subsetData.length?subsetData:pokemonData);
    const reference=standardizationReference||calculateStandardization(referenceData);
    const model={reference,pca:calculateGlobalPCA(referenceData.length>=2?referenceData:pokemonData,reference)};
    const rawStat1=keys.map(k=>Number(pokemon1[k])||0),rawStat2=keys.map(k=>Number(pokemon2[k])||0);
    const statReference=keys.map((key,index)=>reference[labels[index]]);
    const stat1=rawStat1.map((value,index)=>isStandardizedView?(value-statReference[index].mean)/(statReference[index].standardDeviation||1):value);
    const stat2=rawStat2.map((value,index)=>isStandardizedView?(value-statReference[index].mean)/(statReference[index].standardDeviation||1):value);
    const p1Color="#3B82F6",p2Color="#EF4444",pca1Color="#D4AF37",pca2Color="#C0C0C0";
    const setIdentity=(pokemon,imageId,nameId,typeId)=>{
        const image=document.getElementById(imageId),url=pokemon.image_url||(pokemon.image_file_path?"../"+pokemon.image_file_path:"");
        if(image){image.src=url;image.alt=(pokemon.name||"Pokémon")+" official artwork";}
        document.getElementById(nameId).textContent=pokemon.name||"Pokémon";
        document.getElementById(typeId).innerHTML=[pokemon.type_1,pokemon.type_2].filter(Boolean).map(t=>'<span class="pokemon-type-badge" style="background-color:'+(palettes?.types?.[t]||"#64748b")+'">'+String(t).toUpperCase()+'</span>').join(" ");
    };
    setIdentity(pokemon1,"profile-pokemon-image","profile-pokemon-name","profile-pokemon-types");
    setIdentity(pokemon2,"profile-pokemon-image-2","profile-pokemon-name-2","profile-pokemon-types-2");
    // Pokédex numbers are omitted from this comparison panel.
    const base={paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(8,18,31,.25)",font:{family:"Manrope,sans-serif",color:"#c5d0de",size:10},showlegend:true,autosize:true,height:370,hovermode:false,legend:{orientation:"h",x:0.5,xanchor:"center",y:-0.12,font:{size:9}}};
    const statBarExtent=Math.max(1,...stat1.map(Math.abs),...stat2.map(Math.abs))*1.12;
    const statBarMin=isStandardizedView?-statBarExtent:0;
    const statRadarOffset=isStandardizedView?statBarExtent:0;
    const radarStat1=stat1.map(v=>v+statRadarOffset),radarStat2=stat2.map(v=>v+statRadarOffset);
    const polarLayout={bgcolor:"rgba(8,18,31,.25)",domain:{x:[0.20,0.80],y:[0.12,0.88]},radialaxis:{visible:true,angle:90,tickangle:90,range:isStandardizedView?[0,2*statBarExtent]:[0,255],tickvals:isStandardizedView?undefined:[0,50,100,150,200,250],gridcolor:"#34475e",tickfont:{size:8}},angularaxis:{gridcolor:"#34475e",tickfont:{color:"#f1f5fb",size:10},rotation:90,direction:"clockwise"}};
    const statRadar=[
        {type:"scatterpolar",mode:"lines+markers",name:pokemon1.name||"Pokémon 1",r:[...radarStat1,radarStat1[0]],theta:[...labels,labels[0]],fill:"toself",fillcolor:"rgba(59,130,246,.13)",line:{color:p1Color,width:2.4},marker:{color:p1Color,size:4},hoverinfo:"skip"},
        {type:"scatterpolar",mode:"lines+markers",name:pokemon2.name||"Pokémon 2",r:[...radarStat2,radarStat2[0]],theta:[...labels,labels[0]],fill:"toself",fillcolor:"rgba(239,68,68,.13)",line:{color:p2Color,width:2.4},marker:{color:p2Color,size:4},hoverinfo:"skip"}
    ];
    const statBar=[
        {type:"bar",orientation:"h",name:pokemon1.name||"Pokémon 1",x:stat1,y:labels,marker:{color:p1Color},
            text:stat1.map(v=>Number(v).toFixed(isStandardizedView?2:0)),textposition:"inside",insidetextanchor:"middle",textfont:{color:"#ffffff",size:9},showlegend:false,hoverinfo:"skip"},
        {type:"bar",orientation:"h",name:pokemon2.name||"Pokémon 2",x:stat2,y:labels,marker:{color:p2Color},
            text:stat2.map(v=>Number(v).toFixed(isStandardizedView?2:0)),textposition:"inside",insidetextanchor:"middle",textfont:{color:"#ffffff",size:9},showlegend:false,hoverinfo:"skip"},
        {type:"scatter",mode:"markers",name:pokemon1.name||"Pokémon 1",x:[0],y:["HP"],visible:"legendonly",marker:{color:p1Color,size:9},showlegend:true,hoverinfo:"skip"},
        {type:"scatter",mode:"markers",name:pokemon2.name||"Pokémon 2",x:[0],y:["HP"],visible:"legendonly",marker:{color:p2Color,size:9},showlegend:true,hoverinfo:"skip"}
    ];
    const components=(model?.pca?.eigenpairs||[]).slice().sort((a,b)=>b.value-a.value).slice(0,6);
    const pcaScores=p=>{
        const vector=keys.map((key,index)=>{const ref=model.reference[labels[index]];return (Number(p[key])-ref.mean)/(ref.standardDeviation||1)-(model.pca.coordinateMeans[labels[index]]||0);});
        return components.map(pair=>vector.reduce((sum,value,index)=>sum+value*pair.vector[index],0));
    };
    const scores1=pcaScores(pokemon1),scores2=pcaScores(pokemon2),pcLabels=scores1.map((_,i)=>"PC"+(i+1));
    const pcaExtent=Math.max(1,...scores1.map(Math.abs),...scores2.map(Math.abs))*1.15;
    const pcaRadar1=scores1.map(v=>v+pcaExtent),pcaRadar2=scores2.map(v=>v+pcaExtent);
    const pcaTickMin=Math.ceil(-pcaExtent*2)/2,pcaTickMax=Math.floor(pcaExtent*2)/2;
    const pcaValueTicks=Array.from({length:Math.max(1,Math.round((pcaTickMax-pcaTickMin)*2)+1)},(_,i)=>Number((pcaTickMin+i*0.5).toFixed(2)));
    const pcaRadarValuesTicks=Array.from({length:Math.max(1,Math.floor(pcaTickMax)-Math.ceil(pcaTickMin)+1)},(_,i)=>Math.ceil(pcaTickMin)+i);
    const pcaRadarTicks=pcaRadarValuesTicks.map(v=>v+pcaExtent);
    const pcaRadarTickText=pcaRadarValuesTicks.map(String);
    const pcaTickText=pcaValueTicks.map(v=>Math.abs(v-Math.round(v))<1e-8?String(Math.round(v)):"");
    const pcaRadar=[
        {type:"scatterpolar",mode:"lines+markers",name:pokemon1.name||"Pokémon 1",r:[...pcaRadar1,pcaRadar1[0]],theta:[...pcLabels,pcLabels[0]],fill:"toself",fillcolor:"rgba(212,175,55,.12)",line:{color:pca1Color,width:2.4},marker:{color:pca1Color,size:4},hoverinfo:"skip"},
        {type:"scatterpolar",mode:"lines+markers",name:pokemon2.name||"Pokémon 2",r:[...pcaRadar2,pcaRadar2[0]],theta:[...pcLabels,pcLabels[0]],fill:"toself",fillcolor:"rgba(192,192,192,.12)",line:{color:pca2Color,width:2.4},marker:{color:pca2Color,size:4},hoverinfo:"skip"}
    ];
    const pcaBar=[
        {type:"bar",orientation:"h",name:pokemon1.name||"Pokémon 1",x:scores1,y:pcLabels,marker:{color:pca1Color},
            text:scores1.map(v=>v.toFixed(2)),textposition:"inside",insidetextanchor:"middle",textfont:{color:"#101827",size:9},showlegend:false,hoverinfo:"skip"},
        {type:"bar",orientation:"h",name:pokemon2.name||"Pokémon 2",x:scores2,y:pcLabels,marker:{color:pca2Color},
            text:scores2.map(v=>v.toFixed(2)),textposition:"inside",insidetextanchor:"middle",textfont:{color:"#101827",size:9},showlegend:false,hoverinfo:"skip"},
        {type:"scatter",mode:"markers",name:pokemon1.name||"Pokémon 1",x:[0],y:["PC1"],visible:"legendonly",marker:{color:pca1Color,size:9},showlegend:true,hoverinfo:"skip"},
        {type:"scatter",mode:"markers",name:pokemon2.name||"Pokémon 2",x:[0],y:["PC1"],visible:"legendonly",marker:{color:pca2Color,size:9},showlegend:true,hoverinfo:"skip"}
    ];
    const config={responsive:true,displaylogo:false},centerAxis={zeroline:true,zerolinecolor:"#f1f5fb",zerolinewidth:3,showline:true,linecolor:"#f1f5fb",linewidth:2,gridcolor:"#29394f"};
    const plots=[
        Plotly.react("profile-stats-radar",statRadar,{...base,margin:{l:24,r:24,t:18,b:60},polar:polarLayout},config),
        Plotly.react("profile-stats-bar",statBar,{...base,margin:{l:76,r:20,t:18,b:38},barmode:"group",xaxis:{...centerAxis,range:[statBarMin,statBarExtent],title:""},yaxis:{autorange:"reversed",automargin:true,tickfont:{size:9},gridcolor:"rgba(0,0,0,0)"}},config),
        Plotly.react("profile-pca-radar",pcaRadar,{...base,margin:{l:24,r:24,t:18,b:60},polar:{...polarLayout,radialaxis:{...polarLayout.radialaxis,range:[0,2*pcaExtent],tickvals:pcaRadarTicks,ticktext:pcaRadarTickText,zeroline:true,zerolinecolor:"#f1f5fb"}}},config),
        Plotly.react("profile-pca-bar",pcaBar,{...base,margin:{l:48,r:20,t:18,b:38},barmode:"group",xaxis:{...centerAxis,range:[-pcaExtent,pcaExtent],tickmode:"array",tickvals:pcaValueTicks,ticktext:pcaTickText,tickfont:{size:8},title:""},yaxis:{autorange:"reversed",automargin:true,tickfont:{size:9},gridcolor:"rgba(0,0,0,0)"}},config)
    ];
    Promise.all(plots).then(()=>requestAnimationFrame(()=>{syncProfileMetricMode();["profile-stats-radar","profile-stats-bar","profile-pca-radar","profile-pca-bar"].forEach(id=>{const el=document.getElementById(id);if(el&&el._fullLayout)Plotly.Plots.resize(el);});}));
}

function initializeSinglePokemonProfile(){
    const select=document.getElementById("single-profile-pokemon-select");
    if(!select)return;
    document.getElementById("single-profile-view")?.addEventListener("change",()=>{syncProfileMetricMode();renderSinglePokemonProfile(getAnalysisPokemon(getFilteredPokemon()));});
    const sorted=[...pokemonData].sort((a,b)=>(Number(a.pokedex_number)||0)-(Number(b.pokedex_number)||0)||String(a.name).localeCompare(String(b.name)));
    select.replaceChildren(...sorted.map((p,i)=>new Option("#"+String(p.pokedex_number??"—").padStart(4,"0")+" · "+(p.name||p.pokemon_id||"Pokémon"),String(i))));
    const defaultIndex=sorted.findIndex(p=>String(p.name||"").toLowerCase()==="rayquaza");
    select.value=String(Math.max(0,defaultIndex));
    select.addEventListener("change",()=>renderSinglePokemonProfile(getAnalysisPokemon(getFilteredPokemon())));
}
function renderEvolutionChain(pokemon){
    const root=document.getElementById("single-profile-evolution-chain");
    if(!root)return;
    const chainId=pokemon.evolution_chain_id;
    const currentSpecies=String(pokemon.species_id??pokemon.species??pokemon.pokemon_id);
    const related=chainId==null?[]:pokemonData.filter(p=>
        p.evolution_chain_id===chainId &&
        String(p.species_id??p.species??p.pokemon_id)!==currentSpecies &&
        p.is_mega!==true && p.is_alternate!==true && p.is_default_variety!==false
    );
    const unique=new Map();
    related.forEach(p=>{
        const key=String(p.species_id??p.species??p.pokemon_id);
        if(!unique.has(key))unique.set(key,p);
    });
    const entries=[...unique.values()].sort((a,b)=>(Number(a.stage)||0)-(Number(b.stage)||0)||(Number(a.pokedex_number)||0)-(Number(b.pokedex_number)||0));
    root.replaceChildren();
    if(!entries.length){
        const empty=document.createElement("p");
        empty.className="evolution-chain-empty";
        empty.textContent="No pre-evolutions or evolutions.";
        root.appendChild(empty);
        return;
    }
    const previous=entries.filter(p=>(Number(p.stage)||0)<(Number(pokemon.stage)||0));
    const next=entries.filter(p=>(Number(p.stage)||0)>(Number(pokemon.stage)||0));
    const groups=[["Pre-Evolutions",previous],["Evolutions",next]];
    groups.forEach(([label,items])=>{
        if(!items.length)return;
        const group=document.createElement("div");
        group.className="evolution-chain-group";
        const heading=document.createElement("h5");
        heading.textContent=label;
        const cards=document.createElement("div");
        cards.className="evolution-chain-card-row";
        items.forEach(p=>{
            const card=document.createElement("div");
            card.className="evolution-chain-card";
            const image=document.createElement("img");
            image.src=p.image_url||(p.image_file_path?"../"+p.image_file_path:"");
            image.alt=(p.name||"Pokémon")+" official artwork";
            image.loading="lazy";
            const dexNumber=document.createElement("small");
            dexNumber.className="evolution-chain-dex-number";
            dexNumber.textContent="#"+String(p.pokedex_number??"—").padStart(4,"0");
            const name=document.createElement("strong");
            name.textContent=p.name||p.pokemon_id||"Pokémon";
            const types=document.createElement("div");
            types.className="evolution-chain-types";
            [p.type_1,p.type_2].filter(Boolean).forEach(type=>{
                const badge=document.createElement("span");
                badge.className="pokemon-type-badge";
                badge.textContent=String(type).toUpperCase();
                badge.style.backgroundColor=palettes?.types?.[type]||"#64748b";
                types.appendChild(badge);
            });
            card.append(image,dexNumber,name,types);
            cards.appendChild(card);
        });
        group.append(heading,cards);
        root.appendChild(group);
    });
}
function renderSinglePokemonProfile(data){
    const select=document.getElementById("single-profile-pokemon-select");
    if(!select||!window.Plotly||!pokemonData.length)return;
    const sorted=[...pokemonData].sort((a,b)=>(Number(a.pokedex_number)||0)-(Number(b.pokedex_number)||0)||String(a.name).localeCompare(String(b.name)));
    const pokemon=sorted[Number(select.value)||0];
    if(!pokemon)return;
    const referenceData=data||[];
    const keys=["hp","attack","defense","sp_atk","sp_def","speed"],labels=["HP","Attack","Defense","Sp. Atk","Sp. Def","Speed"];
    const activeReferenceData=standardizationMethod==="full"?pokemonData:referenceData;
    const pcaStats=standardizationReference||calculateStandardization(activeReferenceData.length?activeReferenceData:pokemonData);
    const stats=pcaStats;
    const pca=calculateGlobalPCA(activeReferenceData.length>=2?activeReferenceData:pokemonData,pcaStats);
    if(!activeReferenceData.length){
    
        const emptyLayout={paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(8,18,31,.25)",annotations:[{text:"No Pokémon in the current subset",showarrow:false,x:0.5,y:0.5,xref:"paper",yref:"paper",font:{color:"#c5d0de"}}]};
        ["single-profile-stats-radar","single-profile-stats-bar","single-profile-pca-radar","single-profile-pca-bar"].forEach(id=>Plotly.react(id,[],emptyLayout,{responsive:true,displaylogo:false}));
        return;
    }
    const meanRaw=keys.map(key=>activeReferenceData.reduce((sum,p)=>sum+(Number(p[key])||0),0)/activeReferenceData.length);
    const raw=keys.map(key=>Number(pokemon[key])||0);
    const selectedValues=raw.map((value,i)=>isStandardizedView?(value-stats[labels[i]].mean)/stats[labels[i]].standardDeviation:value);
    const meanValues=meanRaw.map((value,i)=>isStandardizedView?(value-stats[labels[i]].mean)/stats[labels[i]].standardDeviation:value);
    const image=document.getElementById("single-profile-pokemon-image");
    if(image){image.src=pokemon.image_url||(pokemon.image_file_path?"../"+pokemon.image_file_path:"");image.alt=(pokemon.name||"Pokémon")+" official artwork";}
    document.getElementById("single-profile-pokemon-name").textContent=pokemon.name||"Pokémon";
    document.getElementById("single-profile-pokemon-types").innerHTML=[pokemon.type_1,pokemon.type_2].filter(Boolean).map(t=>'<span class="pokemon-type-badge" style="background-color:'+(palettes?.types?.[t]||"#64748b")+'">'+String(t).toUpperCase()+'</span>').join(" ");
    const setDetail=(id,value)=>{const node=document.getElementById(id);if(node)node.textContent=value==null||value===""?"—":String(value);};
    const generationNumber=Number(pokemon.generation_introduced),speciesGenerationNumber=Number(pokemon.evolution_line_generation);
    const generationRoman=["","I","II","III","IV","V","VI","VII","VIII","IX"];
    const generationLabel=generationNumber?("Generation "+(generationRoman[generationNumber]||generationNumber)):(pokemon.generation||"—");
    const speciesGenerationLabel=speciesGenerationNumber?("Generation "+(generationRoman[speciesGenerationNumber]||speciesGenerationNumber)):"—";
    const statuses=[pokemon.is_legendary?"Legendary":"",pokemon.is_mythical?"Mythical":"",pokemon.is_baby?"Baby":"",pokemon.is_mega?"Mega Evolution":"",pokemon.regional_form?String(pokemon.regional_form)+" Form":"",pokemon.is_alternate?"Alternate Form":""].filter(Boolean).join(" · ");
    const speciesName=String(pokemon.species||pokemon.name||"—").replace(/[-_]/g," ").replace(/\b\w/g,ch=>ch.toUpperCase());
    setDetail("single-profile-region",pokemon.region);
    setDetail("single-profile-generation",generationLabel);
    setDetail("single-profile-species-generation",speciesGenerationLabel);
    setDetail("single-profile-status",statuses||"Standard");
    setDetail("single-profile-species",speciesName);
    setDetail("single-profile-form",pokemon.form||pokemon.regional_form||"Standard");
    setDetail("single-profile-line-length",pokemon.number_of_stages);
    setDetail("single-profile-stage",pokemon.stage?evolutionStageDisplayName(pokemon.stage):"—");
    renderEvolutionChain(pokemon);


    const components=(pca?.eigenpairs||[]).slice().sort((a,b)=>b.value-a.value).slice(0,6);
    const projectPca=values=>{
        const vector=values.map((value,i)=>(value-pcaStats[labels[i]].mean)/pcaStats[labels[i]].standardDeviation-(pca?.coordinateMeans?.[labels[i]]||0));
        return components.map(pair=>vector.reduce((sum,value,i)=>sum+value*pair.vector[i],0));
    };
    const pcaValues=projectPca(raw),pcaMeanValues=projectPca(meanRaw);
    const pcLabels=pcaValues.map((_,i)=>"PC"+(i+1));
    const p1="#3B82F6",meanColor="#EF4444",pcaColor="#D4AF37",pcaMeanColor="#C0C0C0";
    const base={paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(8,18,31,.25)",font:{family:"Manrope,sans-serif",color:"#c5d0de",size:10},showlegend:true,autosize:true,height:370,hovermode:false,legend:{orientation:"h",x:0.5,xanchor:"center",y:-0.12,font:{size:9}}};
    const statRange=isStandardizedView?Math.max(1,...selectedValues.map(Math.abs),...meanValues.map(Math.abs))*1.2:Math.max(1,...selectedValues,...meanValues)*1.12;
    const radarOffset=isStandardizedView?statRange:0;
    const radarSelected=selectedValues.map(value=>value+radarOffset),radarMean=meanValues.map(value=>value+radarOffset);
    const statRadar=[
        {type:"scatterpolar",mode:"lines+markers",name:pokemon.name||"Pokémon",r:[...radarSelected,radarSelected[0]],theta:[...labels,labels[0]],fill:"toself",fillcolor:"rgba(59,130,246,.13)",line:{color:p1,width:2.4},marker:{color:p1,size:4},hoverinfo:"skip"},
        {type:"scatterpolar",mode:"lines+markers",name:"Reference Mean",r:[...radarMean,radarMean[0]],theta:[...labels,labels[0]],fill:"toself",fillcolor:"rgba(239,68,68,.10)",line:{color:meanColor,width:2.2,dash:"dash"},marker:{color:meanColor,size:4},hoverinfo:"skip"}
    ];
    const statBar=[
        {type:"bar",orientation:"h",name:pokemon.name||"Pokémon",x:selectedValues,y:labels,marker:{color:p1},
            text:selectedValues.map(v=>Number(v).toFixed(isStandardizedView?2:0)),textposition:"inside",insidetextanchor:"middle",textfont:{color:"#ffffff",size:9},hoverinfo:"skip"},
        {type:"bar",orientation:"h",name:"Reference Mean",x:meanValues,y:labels,marker:{color:meanColor},
            text:meanValues.map(v=>Number(v).toFixed(isStandardizedView?2:0)),textposition:"inside",insidetextanchor:"middle",textfont:{color:"#ffffff",size:9},hoverinfo:"skip"}
    ];
    const pcaBarExtent=Math.max(1,...pcaValues.map(Math.abs),...pcaMeanValues.map(Math.abs))*1.15;
    const pcaRadarOffset=pcaBarExtent,pcaRadarValues=pcaValues.map(v=>v+pcaRadarOffset),pcaRadarMean=pcaMeanValues.map(v=>v+pcaRadarOffset);
    const pcaTickMin=Math.ceil(-pcaBarExtent*2)/2,pcaTickMax=Math.floor(pcaBarExtent*2)/2;
    const pcaValueTicks=Array.from({length:Math.max(1,Math.round((pcaTickMax-pcaTickMin)*2)+1)},(_,i)=>Number((pcaTickMin+i*0.5).toFixed(2)));
    const pcaRadarValuesTicks=Array.from({length:Math.max(1,Math.floor(pcaTickMax)-Math.ceil(pcaTickMin)+1)},(_,i)=>Math.ceil(pcaTickMin)+i);
    const pcaRadarTicks=pcaRadarValuesTicks.map(v=>v+pcaRadarOffset);
    const pcaRadarTickText=pcaRadarValuesTicks.map(String);
    const pcaTickText=pcaValueTicks.map(v=>Math.abs(v-Math.round(v))<1e-8?String(Math.round(v)):"");
    const pcaRadar=[
        {type:"scatterpolar",mode:"lines+markers",name:pokemon.name||"Pokémon",r:[...pcaRadarValues,...(pcaRadarValues.length?[pcaRadarValues[0]]:[])],theta:[...pcLabels,...(pcLabels.length?[pcLabels[0]]:[])],fill:"toself",fillcolor:"rgba(212,175,55,.13)",line:{color:pcaColor,width:2.4},marker:{color:pcaColor,size:4},hoverinfo:"skip"},
        {type:"scatterpolar",mode:"lines+markers",name:"Reference Mean",r:[...pcaRadarMean,...(pcaRadarMean.length?[pcaRadarMean[0]]:[])],theta:[...pcLabels,...(pcLabels.length?[pcLabels[0]]:[])],line:{color:pcaMeanColor,width:2,dash:"dash"},marker:{color:pcaMeanColor,size:3},hoverinfo:"skip"}
    ];
    const pcaBar=[
        {type:"bar",orientation:"h",name:pokemon.name||"Pokémon",x:pcaValues,y:pcLabels,marker:{color:pcaColor},
            text:pcaValues.map(v=>Number(v).toFixed(2)),textposition:"inside",insidetextanchor:"middle",textfont:{color:"#101827",size:9},hoverinfo:"skip"},
        {type:"bar",orientation:"h",name:"Reference Mean",x:pcaMeanValues,y:pcLabels,marker:{color:pcaMeanColor},
            text:pcaMeanValues.map(v=>Number(v).toFixed(2)),textposition:"inside",insidetextanchor:"middle",textfont:{color:"#101827",size:9},hoverinfo:"skip"}
    ];
    const config={responsive:true,displaylogo:false};
    const polar={bgcolor:"rgba(8,18,31,.25)",domain:{x:[0.2,0.8],y:[0.12,0.88]},radialaxis:{visible:true,angle:90,tickangle:90,range:isStandardizedView?[0,2*statRange]:[0,255],tickvals:isStandardizedView?[0,statRange/2,statRange,1.5*statRange,2*statRange]:undefined,ticktext:isStandardizedView?[-statRange,-statRange/2,0,statRange/2,statRange].map(v=>Number(v.toFixed(1)).toString()):undefined,gridcolor:"#34475e",tickfont:{size:8}},angularaxis:{gridcolor:"#34475e",tickfont:{color:"#f1f5fb",size:10},rotation:90,direction:"clockwise"}};
    const center={zeroline:true,zerolinecolor:"#f1f5fb",zerolinewidth:3,showline:true,linecolor:"#f1f5fb",linewidth:2,gridcolor:"#29394f"};
    const plots=[
        Plotly.react("single-profile-stats-radar",statRadar,{...base,margin:{l:24,r:24,t:18,b:60},polar},config),
        Plotly.react("single-profile-stats-bar",statBar,{...base,margin:{l:76,r:20,t:18,b:38},barmode:"group",xaxis:{...center,range:isStandardizedView?[-statRange,statRange]:[0,statRange],title:""},yaxis:{autorange:"reversed",automargin:true,gridcolor:"rgba(0,0,0,0)"}},config),
        Plotly.react("single-profile-pca-radar",pcaRadar,{...base,margin:{l:24,r:24,t:18,b:60},polar:{...polar,radialaxis:{...polar.radialaxis,range:[0,2*pcaBarExtent],tickvals:pcaRadarTicks,ticktext:pcaRadarTickText}}},config),
        Plotly.react("single-profile-pca-bar",pcaBar,{...base,margin:{l:48,r:20,t:18,b:38},barmode:"group",xaxis:{...center,range:[-pcaBarExtent,pcaBarExtent],tickmode:"array",tickvals:pcaValueTicks,ticktext:pcaTickText,tickfont:{size:8},title:""},yaxis:{autorange:"reversed",automargin:true,gridcolor:"rgba(0,0,0,0)"}},config)
    ];
    Promise.all(plots).then(()=>requestAnimationFrame(()=>{syncProfileMetricMode();["single-profile-stats-radar","single-profile-stats-bar","single-profile-pca-radar","single-profile-pca-bar"].forEach(id=>{const el=document.getElementById(id);if(el&&el._fullLayout)Plotly.Plots.resize(el);});}));
}

function updateCategoricalExplorer(data, activePage) {
    switch (activePage) {
        case "pokemon-profile-explorer":
            renderPokemonProfile(data);
            break;
        case "single-pokemon-explorer":
            renderSinglePokemonProfile(data);
            break;
        case "single-variable-explorer":
            renderSingleVariableExplorer(data);
            break;
        case "single-categorical-explorer":
            renderSingleCategoricalExplorer(data);
            break;
        case "categorical-explorer":
            renderCategoricalExplorer(data);
            break;
        case "mixed-explorer":
            renderMixedExplorer(data);
            break;
        case "three-variables-explorer":
            renderThreeVariablesExplorer(data);
            break;
        case "pairplot":
            renderPairplot(data);
            break;
    }
}
