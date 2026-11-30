
// =========================================
// POKEMON STATS — STAT LAB
// =========================================

let pokemonData = [];
let palettes = {};

// Statistical feature visibility.
const visualFeatureVisibility = {
    linearFit: false,
    linearFit6: false,
    pcaEllipse1: false,
    pcaEllipse2: false,
    pcaEllipse3: false,
    pca2dAxis1: false,
    pca2dAxis2: false,
    pcaAxis1: false,
    pcaAxis2: false,
    pcaAxis3: false,
    pcaAxis4: false,
    pcaAxis5: false,
    pcaAxis6: false,
    pca6Ellipse1: false,
    pca6Ellipse2: false,
    pca6Ellipse3: false
};

const hiddenPokemonTypes = new Set();

let selectedPokemonIds = null;

const pokemonRowIds = new WeakMap();

const boundCharts = new WeakSet();

let suppressSelectionEvents = false;
let renderGeneration = 0;
let isStandardizedView = false;
let referencePopulationMode = "full";
let standardizationReference = null;
let standardizationReferenceInfo = {
    label: "Full dataset",
    count: 0
};


// =========================================
// STAT DEFINITIONS
// =========================================

const STAT_FIELDS = {
    "Total": "total",
    "HP": "hp",
    "Attack": "attack",
    "Defense": "defense",
    "Sp. Atk": "sp_atk",
    "Sp. Def": "sp_def",
    "Speed": "speed"
};

const STAT_COLUMNS = Object.keys(STAT_FIELDS);

// Total is derived from the six base stats.
// PCA itself uses only these six features.
const PCA_FEATURES = STAT_COLUMNS.slice(1);

const PC_COLORS = [
    "#F59E0B",
    "#A78BFA",
    "#65D6D1",
    "#FF6B81",
    "#60A5FA",
    "#F472B6"
];


// =========================================
// LOAD DATA
// =========================================

async function loadDashboardData() {

    try {

        const [pokemonResponse, colorsResponse] =
            await Promise.all([
                fetch("data/pokemon.json"),
                fetch("data/colors.json")
            ]);

        if (!pokemonResponse.ok || !colorsResponse.ok) {
            throw new Error("Could not load JSON files.");
        }

        [pokemonData, palettes] = await Promise.all([
            pokemonResponse.json(),
            colorsResponse.json()
        ]);

        pokemonData.forEach((pokemon, index) => {
            pokemonRowIds.set(pokemon, index);
        });

        console.log(`Loaded ${pokemonData.length} Pokémon.`);

        initializeDashboard();

    } catch (error) {

        console.error("Dashboard loading failed:", error);

        document.getElementById("raw-scatter").textContent =
            "Could not load Pokémon data. Check the browser console.";
    }
}


// =========================================
// INITIALIZATION
// =========================================

function initializeDashboard() {

    populateSelect("x-axis", STAT_COLUMNS);
    populateSelect("y-axis", STAT_COLUMNS);

    document.getElementById("x-axis").value = "Attack";
    document.getElementById("y-axis").value = "Speed";

    const types = Object.keys(palettes.types)
        .filter(type => type[0] === type[0].toUpperCase())
        .sort();

    populateSelect("type-filter", types, true);
    populateSelect("secondary-type-filter", types);

    document.getElementById("secondary-type-filter").add(
        new Option("Any Secondary Type", "all"),
        0
    );

    document.getElementById("type-filter").value = "all";
    document.getElementById("secondary-type-filter").value = "all";
    document.getElementById("type-count-filter").value = "all";

    [
        "secondary-type-filter",
        "type-count-filter",
        "type-filter",
        "x-axis",
        "y-axis"
    ].forEach(id => {
        document.getElementById(id)
            .addEventListener("change", updateChart);
    });

    document.getElementById("min-total").addEventListener(
        "input",
        event => {

            document.getElementById("min-total-value").textContent =
                event.target.value;

            updateChart();
        }
    );

    document.getElementById("search").addEventListener(
        "input",
        updateChart
    );

    document.getElementById("reset-button").addEventListener(
        "click",
        resetFilters
    );

    document.getElementById("full-reference-button").addEventListener("click", () => {
        setReferencePopulationMode("full");
    });
    document.getElementById("subset-reference-button").addEventListener("click", () => {
        setReferencePopulationMode("subset");
    });

    document.getElementById("raw-view-button").addEventListener("click", () => {
        setDisplayMode(false);
    });

    document.getElementById("standard-view-button").addEventListener("click", () => {
        setDisplayMode(true);
    });

    // Initial reference is the complete dataset.
    standardizationReference = calculateStandardization(pokemonData);
    standardizationReferenceInfo = {
        label: "Full dataset",
        count: pokemonData.length
    };

    updateChart();
}


function setDisplayMode(standardized) {
    if (isStandardizedView === standardized) return;
    isStandardizedView = standardized;

    document.getElementById("raw-view-button").classList.toggle("active", !standardized);
    document.getElementById("raw-view-button").setAttribute("aria-pressed", String(!standardized));
    document.getElementById("standard-view-button").classList.toggle("active", standardized);
    document.getElementById("standard-view-button").setAttribute("aria-pressed", String(standardized));
    document.getElementById("view-description").textContent = standardized
        ? "Z-scores relative to the selected standardization reference"
        : "Original Pokémon base-stat values";

    updateChart();
}


// =========================================
// SELECT HELPER
// =========================================

function populateSelect(elementId, options, preserveDefault = false) {

    const select = document.getElementById(elementId);

    if (!preserveDefault) {
        select.innerHTML = "";
    }

    options.forEach(option => {
        select.add(new Option(option, option));
    });
}


// =========================================
// POKEMON DISPLAY TYPE
// =========================================

function getDisplayType(
    pokemon,
    selectedPrimary,
    selectedSecondary
) {

    const type1 = pokemon.type_1;
    const type2 = pokemon.type_2;

    if (
        selectedPrimary !== "all" &&
        selectedSecondary !== "all"
    ) {
        return type1 === selectedPrimary ? type2 : type1;
    }

    if (selectedPrimary !== "all") {
        return type2 || type1;
    }

    if (selectedSecondary !== "all") {
        return type1;
    }

    return type1;
}


// =========================================
// FILTER DATA — VISUAL DATA
// =========================================

function getFilteredPokemon() {

    const selectedType =
        document.getElementById("type-filter").value;

    const selectedSecondaryType =
        document.getElementById("secondary-type-filter").value;

    const selectedTypeCount =
        document.getElementById("type-count-filter").value;

    const minTotal = Number(
        document.getElementById("min-total").value
    );

    const search = document.getElementById("search")
        .value.trim().toLowerCase();

    return pokemonData.filter(pokemon => {

        const matchesPrimaryType =
            selectedType === "all" ||
            pokemon.type_1 === selectedType;

        const matchesSecondaryType =
            selectedSecondaryType === "all" ||
            pokemon.type_2 === selectedSecondaryType;

        const matchesTypeCount =
            selectedTypeCount === "all" ||
            String(pokemon.number_of_types) === selectedTypeCount;

        const matchesTotal =
            pokemon.total >= minTotal;

        const matchesSearch =
            pokemon.name.toLowerCase().includes(search);

        return (
            matchesPrimaryType &&
            matchesSecondaryType &&
            matchesTypeCount &&
            matchesTotal &&
            matchesSearch
        );
    });
}


// =========================================
// FILTER DATA — ANALYSIS DATA
// =========================================

function getAnalysisPokemon(visualData) {

    const selectedPrimary =
        document.getElementById("type-filter").value;

    const selectedSecondary =
        document.getElementById("secondary-type-filter").value;

    return visualData.filter(pokemon => {

        const displayType = getDisplayType(
            pokemon,
            selectedPrimary,
            selectedSecondary
        );

        const typeIsVisible =
            !hiddenPokemonTypes.has(displayType);

        const rowId = pokemonRowIds.get(pokemon);

        const isSelected =
            selectedPokemonIds === null ||
            selectedPokemonIds.has(rowId);

        return typeIsVisible && isSelected;
    });
}


// =========================================
// SUMMARY METRICS
// =========================================



// =========================================
// STANDARDIZATION
// =========================================

// Calculate means and population standard deviations
// using the active analysis population.
//
// We include Total for plotting, but PCA itself uses
// only the six individual base stats.

function calculateStandardization(data) {

    const statistics = {};

    STAT_COLUMNS.forEach(stat => {

        const field = STAT_FIELDS[stat];

        const values = data
            .map(pokemon => Number(pokemon[field]))
            .filter(Number.isFinite);

        const mean = values.length
            ? values.reduce((sum, value) => sum + value, 0) /
              values.length
            : 0;

        const variance = values.length
            ? values.reduce(
                (sum, value) => sum + (value - mean) ** 2,
                0
            ) / values.length
            : 0;

        const standardDeviation = Math.sqrt(variance);

        statistics[stat] = {
            mean,
            standardDeviation:
                standardDeviation > 0 ? standardDeviation : 1
        };
    });

    return statistics;
}



function setReferencePopulationMode(mode) {
    if (mode !== "full" && mode !== "subset") return;

    const analysisData = getAnalysisPokemon(getFilteredPokemon());
    if (mode === "subset" && analysisData.length === 0) return;

    referencePopulationMode = mode;

    const fullButton = document.getElementById("full-reference-button");
    const subsetButton = document.getElementById("subset-reference-button");

    fullButton.classList.toggle("active", mode === "full");
    fullButton.setAttribute("aria-pressed", String(mode === "full"));
    subsetButton.classList.toggle("active", mode === "subset");
    subsetButton.setAttribute("aria-pressed", String(mode === "subset"));

    updateChart();
}


function getStandardizedValue(pokemon, stat, statistics) {

    const rawValue = Number(pokemon[STAT_FIELDS[stat]]);

    const { mean, standardDeviation } = statistics[stat];

    return (rawValue - mean) / standardDeviation;
}


// =========================================
// LINEAR REGRESSION
// =========================================

function calculateLinearRegression(
    data,
    xStat,
    yStat,
    statistics = null,
    standardized = false
) {

    const points = data
        .map(pokemon => ({
            x: getCoordinateValue(pokemon, xStat, statistics, standardized),
            y: getCoordinateValue(pokemon, yStat, statistics, standardized)
        }))
        .filter(point =>
            Number.isFinite(point.x) &&
            Number.isFinite(point.y)
        );

    if (points.length < 2) return null;

    const meanX = points.reduce((sum, point) => sum + point.x, 0) / points.length;
    const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length;

    const ssX = points.reduce(
        (sum, point) => sum + (point.x - meanX) ** 2, 0
    );
    const ssY = points.reduce(
        (sum, point) => sum + (point.y - meanY) ** 2, 0
    );
    const covariance = points.reduce(
        (sum, point) => sum + (point.x - meanX) * (point.y - meanY), 0
    );

    if (ssX === 0) return null;

    const slope = covariance / ssX;
    const intercept = meanY - slope * meanX;
    const minX = Math.min(...points.map(point => point.x));
    const maxX = Math.max(...points.map(point => point.x));
    const r = ssY === 0 ? null : covariance / Math.sqrt(ssX * ssY);

    return {
        x: [minX, maxX],
        y: [slope * minX + intercept, slope * maxX + intercept],
        slope,
        intercept,
        r
    };
}

// =========================================
// JACOBI EIGENDECOMPOSITION
// =========================================

// Computes eigenvalues and eigenvectors of a real,
// symmetric matrix.
//
// Eigenvectors are returned as columns.

function jacobiEigenDecomposition(matrix) {

    const n = matrix.length;

    const A = matrix.map(row => [...row]);

    const V = Array.from(
        { length: n },
        (_, i) => Array.from(
            { length: n },
            (_, j) => i === j ? 1 : 0
        )
    );

    const maxIterations = 100 * n * n;

    for (let iteration = 0; iteration < maxIterations; iteration++) {

        let p = 0;
        let q = 1;
        let maxOffDiagonal = 0;

        // Find the largest off-diagonal element.
        for (let i = 0; i < n; i++) {

            for (let j = i + 1; j < n; j++) {

                const value = Math.abs(A[i][j]);

                if (value > maxOffDiagonal) {

                    maxOffDiagonal = value;

                    p = i;
                    q = j;
                }
            }
        }

        if (maxOffDiagonal < 1e-12) break;

        const app = A[p][p];
        const aqq = A[q][q];
        const apq = A[p][q];

        const tau = (aqq - app) / (2 * apq);

        const t = tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));

        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        // Rotate the matrix.
        for (let k = 0; k < n; k++) {

            if (k === p || k === q) continue;

            const akp = A[k][p];
            const akq = A[k][q];

            A[k][p] = c * akp - s * akq;
            A[p][k] = A[k][p];

            A[k][q] = s * akp + c * akq;
            A[q][k] = A[k][q];
        }

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;

        A[p][q] = 0;
        A[q][p] = 0;

        // Accumulate eigenvector rotations.
        for (let k = 0; k < n; k++) {

            const vkp = V[k][p];
            const vkq = V[k][q];

            V[k][p] = c * vkp - s * vkq;
            V[k][q] = s * vkp + c * vkq;
        }
    }

    const eigenpairs = Array.from(
        { length: n },
        (_, index) => ({

            value: A[index][index],

            vector: V.map(row => row[index])

        })
    );

    eigenpairs.sort((a, b) => b.value - a.value);

    // Eigenvector signs are mathematically arbitrary.
    // Fix their orientation for consistent visual output.
    eigenpairs.forEach(pair => {

        const largestIndex = pair.vector.reduce(
            (best, value, index, array) =>
                Math.abs(value) > Math.abs(array[best])
                    ? index
                    : best,
            0
        );

        if (pair.vector[largestIndex] < 0) {
            pair.vector = pair.vector.map(value => -value);
        }
    });

    return eigenpairs;
}


// =========================================
// GLOBAL SIX-DIMENSIONAL PCA
// =========================================

function calculateGlobalPCA(data, statistics) {

    if (data.length < 2) return null;

    const n = PCA_FEATURES.length;

    // Every Pokémon becomes a six-dimensional
    // standardized feature vector.
    const standardizedRows = data.map(pokemon =>

        PCA_FEATURES.map(stat =>
            getStandardizedValue(pokemon, stat, statistics)
        )

    );

    // Center the selected analysis population in the fixed reference
    // coordinate system before building its 6 x 6 covariance matrix.
    const featureMeans = PCA_FEATURES.map((_, index) =>
        standardizedRows.reduce((sum, row) => sum + row[index], 0) /
        standardizedRows.length
    );

    const covariance = Array.from(
        { length: n },
        () => Array(n).fill(0)
    );

    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {

            let sum = 0;

            standardizedRows.forEach(row => {
                sum +=
                    (row[i] - featureMeans[i]) *
                    (row[j] - featureMeans[j]);
            });

            covariance[i][j] = sum / (data.length - 1);
        }
    }

    const eigenpairs = jacobiEigenDecomposition(covariance);

    const totalVariance = eigenpairs.reduce(
        (sum, pair) => sum + Math.max(0, pair.value),
        0
    );

    const coordinateMeans = {};

    STAT_COLUMNS.forEach(stat => {
        const values = data.map(pokemon =>
            getStandardizedValue(pokemon, stat, statistics)
        );
        coordinateMeans[stat] = values.reduce((sum, value) => sum + value, 0) /
            Math.max(1, values.length);
    });

    return {
        covariance,
        eigenpairs,
        coordinateMeans,

        explainedVariance: eigenpairs.map(pair =>
            totalVariance > 0
                ? Math.max(0, pair.value) / totalVariance
                : 0
        ),

        pointCount: data.length
    };
}


// =========================================
// PROJECT GLOBAL PCA COMPONENTS
// =========================================

// For ordinary stats, projection is the corresponding
// coordinate of the six-dimensional eigenvector.
//
// Total is a derived coordinate. Since Total is the sum
// of the six raw stats, its standardized projection is:
//
// sum(sigma_j * v_j) / sigma_Total

function getComponentProjection(
    stat,
    eigenvector,
    statistics
) {

    if (PCA_FEATURES.includes(stat)) {

        return eigenvector[PCA_FEATURES.indexOf(stat)];
    }

    if (stat === "Total") {

        const totalSD =
            statistics.Total.standardDeviation;

        return PCA_FEATURES.reduce(
            (sum, feature, index) => {

                return sum +
                    statistics[feature].standardDeviation *
                    eigenvector[index];

            },
            0
        ) / totalSD;
    }

    return 0;
}


// Fit Y as a function of the other five base-stat dimensions. The
// displayed 6D fit is the slice through the multivariate regression at the
// reference means of the other predictors, projected onto the selected X/Y plane.
function solveLinearSystem(matrix, vector) {
    const a = matrix.map((row, i) => [...row, vector[i]]);
    const n = vector.length;
    for (let col = 0; col < n; col++) {
        let pivot = col;
        for (let row = col + 1; row < n; row++) {
            if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
        }
        if (Math.abs(a[pivot][col]) < 1e-10) return null;
        [a[col], a[pivot]] = [a[pivot], a[col]];
        const divisor = a[col][col];
        for (let j = col; j <= n; j++) a[col][j] /= divisor;
        for (let row = 0; row < n; row++) {
            if (row === col) continue;
            const factor = a[row][col];
            for (let j = col; j <= n; j++) a[row][j] -= factor * a[col][j];
        }
    }
    return a.map(row => row[n]);
}

function createSixDimensionalLinearFitTrace(data, xStat, yStat, statistics) {
    if (!PCA_FEATURES.includes(yStat) || !PCA_FEATURES.includes(xStat) || xStat === yStat || data.length < 7) return null;
    const predictors = PCA_FEATURES.filter(feature => feature !== yStat);
    const xIndex = predictors.indexOf(xStat);
    if (xIndex < 0) return null;
    const rows = data.map(p => [1, ...predictors.map(feature => getStandardizedValue(p, feature, statistics)), getStandardizedValue(p, yStat, statistics)])
        .filter(row => row.every(Number.isFinite));
    if (rows.length <= predictors.length + 1) return null;
    const n = predictors.length + 1;
    const xtx = Array.from({length:n}, () => Array(n).fill(0));
    const xty = Array(n).fill(0);
    rows.forEach(row => {
        for (let i=0;i<n;i++) {
            xty[i] += row[i] * row[n];
            for (let j=0;j<n;j++) xtx[i][j] += row[i] * row[j];
        }
    });
    const beta = solveLinearSystem(xtx, xty);
    if (!beta) return null;
    const xValues = data.map(p => getStandardizedValue(p, xStat, statistics)).filter(Number.isFinite);
    if (!xValues.length) return null;
    const minX = Math.min(...xValues), maxX = Math.max(...xValues);
    const meanX = xValues.reduce((a,b)=>a+b,0)/xValues.length;
    // Center the displayed line at the data means; other predictors are held at their means.
    const slope = beta[xIndex + 1];
    const meanY = data.map(p => getStandardizedValue(p, yStat, statistics)).filter(Number.isFinite).reduce((a,b)=>a+b,0) / data.length;
    return {
        legend: "legend2", meta: { visualFeature: "linearFit6" },
        x: [minX, maxX], y: [meanY + slope*(minX-meanX), meanY + slope*(maxX-meanX)],
        mode: "lines", type: "scatter", name: "6D Linear Fit (projected)",
        line: {color:"#FF5555", width:3, dash:"solid"}, opacity:0.9, hoverinfo:"skip"
    };
}

// =========================================
// PCA OVERLAY TRACES
// =========================================

function createPCAOverlayTraces(
    pca,
    xStat,
    yStat,
    statistics
) {

    if (!pca) return [];

    const traces = [];

    pca.eigenpairs.forEach((pair, index) => {

        const lambda = Math.max(0, pair.value);

        if (lambda <= 1e-10) return;

        const vector = pair.vector;

        const xProjection = getComponentProjection(
            xStat,
            vector,
            statistics
        );

        const yProjection = getComponentProjection(
            yStat,
            vector,
            statistics
        );

        if (
            Math.abs(xProjection) < 1e-10 &&
            Math.abs(yProjection) < 1e-10
        ) {
            return;
        }

        const radius = 3 * Math.sqrt(lambda);

        const featureKey = `pcaAxis${index + 1}`;

        const explained =
            pca.explainedVariance[index] * 100;

        const centerX = pca.coordinateMeans?.[xStat] ?? 0;
        const centerY = pca.coordinateMeans?.[yStat] ?? 0;

        traces.push({

            meta: {
                visualFeature: featureKey
            },

            x: [
                centerX - radius * xProjection,
                centerX + radius * xProjection
            ],

            y: [
                centerY - radius * yProjection,
                centerY + radius * yProjection
            ],

            mode: "lines",
            type: "scatter",

            legend: "legend2",

            name:
                index === 0
                    ? `PC1 (${explained.toFixed(1)}%)`
                    : `PC${index + 1} (${explained.toFixed(1)}%)`,

            line: {
                color: PC_COLORS[index],
                width: 2.5,
                dash: "solid"
            },

            hoverinfo: "skip"
        });
    });

    return traces;
}


// Project the full 6D covariance ellipsoid onto the selected X/Y
// coordinate plane. This is computed from the 6x6 covariance matrix,
// independently of the selected 2x2 subsystem.
function createSixDimensionalProjectedEllipseTraces(pca, xStat, yStat, statistics) {
    if (!pca) return [];

    const projection = stat => {
        if (PCA_FEATURES.includes(stat)) {
            const v = Array(6).fill(0);
            v[PCA_FEATURES.indexOf(stat)] = 1;
            return v;
        }
        if (stat === "Total") {
            return PCA_FEATURES.map(feature =>
                statistics[feature].standardDeviation /
                statistics.Total.standardDeviation
            );
        }
        return Array(6).fill(0);
    };

    const ax = projection(xStat);
    const ay = projection(yStat);
    const covariance = pca.covariance;
    const quad = (a, b) => a.reduce((sum, ai, i) =>
        sum + ai * b.reduce((inner, bj, j) => inner + covariance[i][j] * bj, 0), 0);

    const cov2 = [
        [quad(ax, ax), quad(ax, ay)],
        [quad(ay, ax), quad(ay, ay)]
    ];
    const eigenpairs = jacobiEigenDecomposition(cov2);
    const meanX = pca.coordinateMeans[xStat] ?? 0;
    const meanY = pca.coordinateMeans[yStat] ?? 0;
    // Chi-square radii corresponding to 68.3%, 95.4%, and 99.7% coverage in 6D.
    const scales6D = [2.6530, 3.5845, 4.4791];
    const coverageLabels = ["1σ", "2σ", "3σ"];
    const colors = ["#FBBF24", "#F97316", "#EF4444"];
    const dashes = ["dot", "dash", "solid"];
    const traces = [];

    [1, 2, 3].forEach((sigma, index) => {
        const radiusScale = scales6D[index];
        const x = [], y = [];
        for (let k = 0; k <= 120; k++) {
            const t = 2 * Math.PI * k / 120;
            const c = Math.cos(t), sn = Math.sin(t);
            const a = eigenpairs[0], b = eigenpairs[1];
            x.push(meanX + radiusScale * (
                Math.sqrt(Math.max(0, a.value)) * a.vector[0] * c +
                Math.sqrt(Math.max(0, b.value)) * b.vector[0] * sn));
            y.push(meanY + radiusScale * (
                Math.sqrt(Math.max(0, a.value)) * a.vector[1] * c +
                Math.sqrt(Math.max(0, b.value)) * b.vector[1] * sn));
        }
        traces.push({
            meta: { visualFeature: `pca6Ellipse${sigma}` },
            x, y, mode: "lines", type: "scatter", legend: "legend2",
            name: `${coverageLabels[index]} Confidence Projection`,
            line: { color: colors[index], width: 1.8, dash: dashes[index] },
            hoverinfo: "skip"
        });
    });
    return traces;
}

// =========================================
// SELECTED TWO-DIMENSIONAL PCA SUBSYSTEM
// =========================================

function calculateTwoDimensionalPCA(data, xStat, yStat, statistics) {

    if (data.length < 2) return null;

    const points = data.map(pokemon => ({
        x: getStandardizedValue(pokemon, xStat, statistics),
        y: getStandardizedValue(pokemon, yStat, statistics)
    })).filter(point => Number.isFinite(point.x) && Number.isFinite(point.y));

    if (points.length < 2) return null;

    const meanX = points.reduce((sum, point) => sum + point.x, 0) / points.length;
    const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length;

    const covariance = [
        [0, 0],
        [0, 0]
    ];

    points.forEach(point => {
        const dx = point.x - meanX;
        const dy = point.y - meanY;
        covariance[0][0] += dx * dx;
        covariance[0][1] += dx * dy;
        covariance[1][0] += dx * dy;
        covariance[1][1] += dy * dy;
    });

    for (let i = 0; i < 2; i++) {
        for (let j = 0; j < 2; j++) {
            covariance[i][j] /= (points.length - 1);
        }
    }

    const eigenpairs = jacobiEigenDecomposition(covariance);

    return {
        meanX,
        meanY,
        eigenpairs,
        pointCount: points.length
    };
}


function getThreeSigmaEllipseRange(pca, axis) {

    if (!pca || !pca.eigenpairs || pca.eigenpairs.length < 2) {
        return null;
    }

    const mean = axis === "x" ? pca.meanX : pca.meanY;
    const component = axis === "x" ? 0 : 1;

    // For an orthonormal eigensystem, the marginal variance is
    // sum(lambda_i * v_i_axis^2). The 3-sigma ellipse reaches
    // mean +/- 3 * sqrt(that variance) on this coordinate.
    const variance = pca.eigenpairs.reduce((sum, pair) => {
        return sum + Math.max(0, pair.value) *
            Math.pow(pair.vector[component], 2);
    }, 0);

    const radius = 3 * Math.sqrt(Math.max(0, variance));
    const padding = Math.max(radius * 0.04, 0.05);

    return [mean - radius - padding, mean + radius + padding];
}


function getSixDimensionalProjectionRange(pca, stat, statistics) {
    if (!pca) return null;
    const vector = PCA_FEATURES.includes(stat)
        ? PCA_FEATURES.map(feature => feature === stat ? 1 : 0)
        : stat === "Total"
            ? PCA_FEATURES.map(feature => statistics[feature].standardDeviation / statistics.Total.standardDeviation)
            : null;
    if (!vector) return null;
    const variance = vector.reduce((sum, ai, i) =>
        sum + ai * vector.reduce((inner, aj, j) => inner + pca.covariance[i][j] * aj, 0), 0);
    const mean = pca.coordinateMeans[stat] ?? 0;
    const radius = 4.4791 * Math.sqrt(Math.max(0, variance));
    const padding = Math.max(radius * 0.04, 0.05);
    return [mean - radius - padding, mean + radius + padding];
}

function expandRangeToInclude(range, extraRange) {
    if (!extraRange) return range;
    return [
        Math.min(range[0], extraRange[0]),
        Math.max(range[1], extraRange[1])
    ];
}


function createTwoDimensionalPCAOverlayTraces(pca) {

    if (!pca) return [];

    const traces = [];
    const ellipseColors = ["#F59E0B", "#A78BFA", "#65D6D1"];
    const ellipseDash = ["dot", "dash", "solid"];

    // Chi-square radii corresponding to 68.3%, 95.4%, and 99.7% coverage in 2D.
    const scales2D = [1.5152, 2.4860, 3.4394];
    const coverageLabels = ["1σ", "2σ", "3σ"];
    [1, 2, 3].forEach((sigma, index) => {
        const radiusScale = scales2D[index];

        const points = 100;
        const x = [];
        const y = [];

        for (let i = 0; i <= points; i++) {

            const theta = (2 * Math.PI * i) / points;
            const c = Math.cos(theta);
            const s = Math.sin(theta);

            const first = pca.eigenpairs[0];
            const second = pca.eigenpairs[1];

            const radius1 = radiusScale * Math.sqrt(Math.max(0, first.value));
            const radius2 = radiusScale * Math.sqrt(Math.max(0, second.value));

            const dx =
                radius1 * first.vector[0] * c +
                radius2 * second.vector[0] * s;

            const dy =
                radius1 * first.vector[1] * c +
                radius2 * second.vector[1] * s;

            x.push(pca.meanX + dx);
            y.push(pca.meanY + dy);
        }

        traces.push({
            meta: { visualFeature: `pcaEllipse${sigma}` },
            x,
            y,
            mode: "lines",
            type: "scatter",
            legend: "legend3",
            name: `${coverageLabels[index]} Confidence Ellipse`,
            line: {
                color: ellipseColors[index],
                width: 1.7,
                dash: ellipseDash[index]
            },
            hoverinfo: "skip"
        });
    });

    // Principal directions of the selected 2D subsystem.
    pca.eigenpairs.forEach((pair, index) => {

        const radius = 3 * Math.sqrt(Math.max(0, pair.value));
        if (radius <= 1e-10) return;

        traces.push({
            meta: { visualFeature: `pca2dAxis${index + 1}` },
            x: [
                pca.meanX - radius * pair.vector[0],
                pca.meanX + radius * pair.vector[0]
            ],
            y: [
                pca.meanY - radius * pair.vector[1],
                pca.meanY + radius * pair.vector[1]
            ],
            mode: "lines",
            type: "scatter",
            legend: "legend3",
            name: `PC${index + 1}`,
            line: {
                color: index === 0 ? "#FFFFFF" : "#94A3B8",
                width: 2,
                dash: "solid"
            },
            hoverinfo: "skip"
        });
    });

    return traces;
}


// =========================================
// COORDINATE HELPERS
// =========================================

function getCoordinateValue(
    pokemon,
    stat,
    statistics,
    standardized
) {

    if (!standardized) {
        return Number(pokemon[STAT_FIELDS[stat]]);
    }

    return getStandardizedValue(
        pokemon,
        stat,
        statistics
    );
}


function getCoordinateRange(
    data,
    stat,
    statistics,
    standardized
) {

    const values = data
        .map(pokemon =>
            getCoordinateValue(
                pokemon,
                stat,
                statistics,
                standardized
            )
        )
        .filter(Number.isFinite);

    if (values.length === 0) {
        return [-1, 1];
    }

    let min = Math.min(...values);
    let max = Math.max(...values);

    if (min === max) {

        const padding = Math.max(1, Math.abs(min) * 0.1);

        return [
            min - padding,
            max + padding
        ];
    }

    const padding = (max - min) * 0.06;

    return [
        min - padding,
        max + padding
    ];
}


// =========================================
// POKEMON SCATTER TRACES
// =========================================

function createPokemonTraces(
    visualData,
    xStat,
    yStat,
    statistics,
    standardized,
    includeLegend
) {

    const selectedPrimary =
        document.getElementById("type-filter").value;

    const selectedSecondary =
        document.getElementById("secondary-type-filter").value;

    const typeGroups = {};

    visualData.forEach(pokemon => {

        const type = getDisplayType(
            pokemon,
            selectedPrimary,
            selectedSecondary
        );

        if (!typeGroups[type]) {
            typeGroups[type] = [];
        }

        typeGroups[type].push(pokemon);
    });

    return Object.entries(typeGroups).map(
        ([type, pokemon]) => {

            const trace = {

                meta: {
                    traceRole: "pokemonType",
                    pokemonType: type
                },

                x: pokemon.map(p =>
                    getCoordinateValue(
                        p,
                        xStat,
                        statistics,
                        standardized
                    )
                ),

                y: pokemon.map(p =>
                    getCoordinateValue(
                        p,
                        yStat,
                        statistics,
                        standardized
                    )
                ),

                text: pokemon.map(p => p.name),

                customdata: pokemon.map(p => [

                    p.type_1,
                    p.type_2,
                    p.total,
                    p.hp,
                    p.attack,
                    p.defense,
                    p.sp_atk,
                    p.sp_def,
                    p.speed,

                    p.image_url || `../${p.image_file_path}`,

                    p.pokedex_number,

                    pokemonRowIds.get(p)
                ]),

                mode: "markers",
                type: "scatter",

                name: type,
                legend: "legend",

                showlegend: includeLegend,

                marker: {
                    color: palettes.types[type] || "#999999",
                    size: 9,
                    opacity: 0.8,

                    line: {
                        color: "#ffffff55",
                        width: 0.5
                    }
                },

                hoverinfo: "none"
            };

            // Keep hidden type traces available in the legend.
            if (hiddenPokemonTypes.has(type)) {
                trace.visible = "legendonly";
            }

            // Restore box/lasso selection.
            if (selectedPokemonIds !== null) {

                const selectedPoints = [];

                pokemon.forEach((p, index) => {

                    const rowId = pokemonRowIds.get(p);

                    if (selectedPokemonIds.has(rowId)) {
                        selectedPoints.push(index);
                    }
                });

                trace.selectedpoints = selectedPoints;

                trace.selected = {
                    marker: {
                        opacity: 0.8
                    }
                };

                trace.unselected = {
                    marker: {
                        opacity: 0
                    }
                };
            }

            return trace;
        }
    );
}


// =========================================
// HISTOGRAMS
// =========================================

function drawMarginalHistogram(
    chartId,
    data,
    stat,
    statistics,
    standardized,
    orientation,
    axisRange
) {
    const values = data
        .map(pokemon => getCoordinateValue(pokemon, stat, statistics, standardized))
        .filter(Number.isFinite);

    // Fixed, zero-anchored "nice" bins keep comparisons stable across filters.
    // Raw stats use 10-point bins; z-scores use quarter-standard-deviation bins.
    const binSize = standardized ? 0.25 : 10;
    const binStart = Math.floor(axisRange[0] / binSize) * binSize;
    const binEnd = Math.ceil(axisRange[1] / binSize) * binSize;
    const binCount = Math.max(1, Math.ceil((binEnd - binStart) / binSize));
    const counts = Array(binCount).fill(0);
    values.forEach(value => {
        if (value < binStart || value > binEnd) return;
        const index = Math.min(binCount - 1, Math.floor((value - binStart) / binSize));
        counts[index] += 1;
    });
    const centers = counts.map((_, i) => binStart + (i + 0.5) * binSize);
    // Hover labels report the actual bin boundaries, not the bar center.
    // Bins are interpreted as [minimum, maximum), except the final bin.
    const binDetails = counts.map((count, i) => [
        binStart + i * binSize,
        binStart + (i + 1) * binSize,
        count,
        i === counts.length - 1
    ]);
    const scaledCounts = counts.map(count => Math.sqrt(count));
    const maxScaled = Math.max(1, ...scaledCounts) * 1.12;
    const color = standardized ? "#A78BFA" : "#65D6D1";

    const trace = orientation === "v" ? {
        type: "bar",
        x: centers,
        y: scaledCounts,
        width: binSize * 0.96,
        customdata: binDetails,
        hovertemplate: standardized
            ? `Bin: [%{customdata[0]:.2f}, %{customdata[1]:.2f}]<br>Count: %{customdata[2]}<extra></extra>`
            : `Bin: [%{customdata[0]:.0f}, %{customdata[1]:.0f}]<br>Count: %{customdata[2]}<extra></extra>`
    } : {
        type: "bar",
        x: scaledCounts,
        y: centers,
        width: binSize * 0.96,
        customdata: binDetails,
        orientation: "h",
        hovertemplate: standardized
            ? `Bin: [%{customdata[0]:.2f}, %{customdata[1]:.2f}]<br>Count: %{customdata[2]}<extra></extra>`
            : `Bin: [%{customdata[0]:.0f}, %{customdata[1]:.0f}]<br>Count: %{customdata[2]}<extra></extra>`
    };
    trace.marker = { color, line: { color: "#152338", width: 1 } };
    trace.opacity = 0.88;

    const sharedMargins = { l: 55, r: 18, t: 12, b: 235 };
    const layout = {
        autosize: true,
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: { color: "#9aabc0", size: 9, family: "Manrope, sans-serif" },
        showlegend: false,
        margin: orientation === "v" ? { ...sharedMargins, t: 8, b: 5 } : sharedMargins,
        bargap: 0.02,
        hoverlabel: { bgcolor: "#152338", bordercolor: color, align: orientation === "h" ? "right" : "left", font: { color: "#ffffff" } }
    };

    if (orientation === "v") {
        layout.xaxis = { range: axisRange, showticklabels: false, showgrid: false, zeroline: false, fixedrange: true };
        layout.yaxis = { range: [0, maxScaled], showticklabels: false, showgrid: false, zeroline: false, fixedrange: true };
    } else {
        layout.xaxis = { range: [maxScaled, 0], showticklabels: false, showgrid: false, zeroline: false, fixedrange: true };
        layout.yaxis = { range: axisRange, showticklabels: false, showgrid: false, zeroline: false, fixedrange: true };
    }

    return Plotly.react(chartId, [trace], layout, {
        responsive: true,
        displaylogo: false,
        displayModeBar: false
    });
}

// =========================================
// SCATTER LAYOUT
// =========================================

function createScatterLayout(
    xStat,
    yStat,
    xRange,
    yRange,
    standardized,
    statistics,
    analysisMeans
) {

    const shapes = [];

    const lineMeans = statistics;
    const xMeanRaw = lineMeans[xStat]?.mean ?? 0;
    const yMeanRaw = lineMeans[yStat]?.mean ?? 0;
    const referenceX = standardized
        ? (xMeanRaw - statistics[xStat].mean) / statistics[xStat].standardDeviation
        : xMeanRaw;
    const referenceY = standardized
        ? (yMeanRaw - statistics[yStat].mean) / statistics[yStat].standardDeviation
        : yMeanRaw;
    const referenceColor = "#F59E0B";

    shapes.push({
        type: "line",
        x0: referenceX,
        x1: referenceX,
        y0: 0,
        y1: 1,
        xref: "x",
        yref: "paper",
        line: { color: referenceColor, width: 1.5, dash: "dash" }
    });

    shapes.push({
        type: "line",
        x0: 0,
        x1: 1,
        y0: referenceY,
        y1: referenceY,
        xref: "paper",
        yref: "y",
        line: { color: referenceColor, width: 1.5, dash: "dash" }
    });

    return {
        autosize: true,
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: {
            color: "#c5d0de",
            family: "Manrope, sans-serif"
        },

        // The larger bottom margin reserves space for the three legend rows.
        // The Y marginal histogram uses these same top/bottom values.
        margin: { l: 55, r: 18, t: 12, b: 235, autoexpand: false },

        xaxis: {
            title: { text: "" },
            range: xRange,
            gridcolor: "#29394f",
            zerolinecolor: "#29394f"
        },

        yaxis: {
            title: {
                text: standardized ? `${yStat} (z-score)` : yStat,
                font: { size: 14, color: "#c5d0de", family: "Manrope, sans-serif" }
            },
            range: yRange,
            gridcolor: "#29394f",
            zerolinecolor: "#29394f"
        },

        shapes,
        dragmode: "zoom",
        selectdirection: "any",

        legend: {
            title: { text: "Pokémon Types" },
            orientation: "h",
            x: 0,
            y: -0.04,
            bgcolor: "rgba(0,0,0,0)",
            font: { color: "#c5d0de", size: 10 }
        },

        legend2: {
            title: { text: "6×6 Projections" },
            orientation: "h",
            x: 0,
            y: -0.23,
            bgcolor: "rgba(0,0,0,0)",
            font: { color: "#c5d0de", size: 10 }
        },

        legend3: {
            title: { text: "2×2 Subsystem" },
            orientation: "h",
            x: 0,
            y: -0.42,
            bgcolor: "rgba(0,0,0,0)",
            font: { color: "#c5d0de", size: 10 }
        },

        hoverlabel: {
            bgcolor: "#152338",
            bordercolor: "#65d6d1",
            font: { color: "#ffffff" }
        }
    };
}

function transformPcaTracesToRaw(traces, xStat, yStat, statistics) {
    const xStats = statistics[xStat];
    const yStats = statistics[yStat];

    return traces.map(trace => ({
        ...trace,
        x: trace.x?.map(value => xStats.mean + value * xStats.standardDeviation),
        y: trace.y?.map(value => yStats.mean + value * yStats.standardDeviation)
    }));
}

function getDisplayAxisRanges(data, xStat, yStat, statistics, standardized, pca2, pca6) {
    const xRange = getCoordinateRange(data, xStat, statistics, standardized);
    const yRange = getCoordinateRange(data, yStat, statistics, standardized);

    if (pca2) {
        let ellipseX = getThreeSigmaEllipseRange(pca2, "x");
        let ellipseY = getThreeSigmaEllipseRange(pca2, "y");

        if (!standardized) {
            const sx = statistics[xStat];
            const sy = statistics[yStat];
            ellipseX = ellipseX.map(value => sx.mean + value * sx.standardDeviation);
            ellipseY = ellipseY.map(value => sy.mean + value * sy.standardDeviation);
        }

        const projectedX = getSixDimensionalProjectionRange(pca6, xStat, statistics);
        const projectedY = getSixDimensionalProjectionRange(pca6, yStat, statistics);
        const expandedX = expandRangeToInclude(expandRangeToInclude(xRange, ellipseX), projectedX);
        const expandedY = expandRangeToInclude(expandRangeToInclude(yRange, ellipseY), projectedY);
        xRange.splice(0, 2, ...expandedX);
        yRange.splice(0, 2, ...expandedY);
    }

    return { xRange, yRange };
}


// =========================================
// DRAW SCATTER PLOT
// =========================================

function drawScatter(
    chartId,
    visualData,
    analysisData,
    statistics,
    standardized,
    pca6,
    pca2,
    analysisMeans,
    ranges
) {
    const xStat = document.getElementById("x-axis").value;
    const yStat = document.getElementById("y-axis").value;
    const { xRange, yRange } = ranges;

    const traces = createPokemonTraces(
        visualData, xStat, yStat, statistics, standardized, true
    );

    const regression = calculateLinearRegression(
        analysisData, xStat, yStat, statistics, standardized
    );

    if (regression) {
        const correlationLabel = regression.r === null
            ? "r = undefined"
            : `r = ${regression.r.toFixed(3)}`;

        traces.push({
            legend: "legend3",
            meta: { visualFeature: "linearFit" },
            x: regression.x,
            y: regression.y,
            mode: "lines",
            type: "scatter",
            name: `Linear Fit (${correlationLabel})`,
            line: { color: "#FF5555", width: 3, dash: "solid" },
            opacity: 0.85,
            hoverinfo: "skip"
        });
    }

    // PCA is always calculated in standardized coordinates. In raw view,
    // transform every PCA overlay back into the reference's original units.
    let pcaTraces = [];
    if (pca6) {
        const fit6 = createSixDimensionalLinearFitTrace(analysisData, xStat, yStat, statistics);
        if (fit6) pcaTraces.push(fit6);
        pcaTraces.push(...createSixDimensionalProjectedEllipseTraces(pca6, xStat, yStat, statistics));
        pcaTraces.push(...createPCAOverlayTraces(pca6, xStat, yStat, statistics));
    }
    if (pca2) pcaTraces.push(...createTwoDimensionalPCAOverlayTraces(pca2));
    if (!standardized) pcaTraces = transformPcaTracesToRaw(pcaTraces, xStat, yStat, statistics);
    traces.push(...pcaTraces);

    traces.forEach(trace => {
        const featureKey = trace.meta?.visualFeature;
        if (!featureKey) return;
        trace.visible = visualFeatureVisibility[featureKey] ? true : "legendonly";
    });

    const layout = createScatterLayout(
        xStat, yStat, xRange, yRange, standardized, statistics, analysisMeans
    );

    return Plotly.react(chartId, traces, layout, {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToAdd: ["select2d", "lasso2d"]
    });
}

// =========================================
// UPDATE DASHBOARD
// =========================================

function updateChart() {
    const generation = ++renderGeneration;
    suppressSelectionEvents = true;

    const visualData = getFilteredPokemon();
    const analysisData = getAnalysisPokemon(visualData);
    const fractionLabel = document.getElementById("population-fraction");
    if (fractionLabel) {
        fractionLabel.textContent = `${analysisData.length.toLocaleString()} / ${pokemonData.length.toLocaleString()} Pokémon`;
        fractionLabel.title = "Pokémon in the active analysis subset / total Pokémon in the dataset";
    }

    const xStat = document.getElementById("x-axis").value;
    const yStat = document.getElementById("y-axis").value;
    const standardized = isStandardizedView;

    // Use one reference population consistently for z-scores, mean lines,
    // regression coordinates, and both PCA systems.
    if (referencePopulationMode === "subset" && analysisData.length > 0) {
        standardizationReference = calculateStandardization(analysisData);
        standardizationReferenceInfo = {
            label: "Current subset",
            count: analysisData.length
        };
    } else if (!standardizationReference || referencePopulationMode === "full") {
        standardizationReference = calculateStandardization(pokemonData);
        standardizationReferenceInfo = {
            label: "Full population",
            count: pokemonData.length
        };
    }

    const statistics = standardizationReference;
    const analysisMeans = statistics;
    const pca6 = calculateGlobalPCA(analysisData, statistics);
    const pca2 = calculateTwoDimensionalPCA(analysisData, xStat, yStat, statistics);

    const status = document.getElementById("standardization-status");
    if (status) {
        status.textContent = referencePopulationMode === "full"
            ? `Using all ${pokemonData.length.toLocaleString()} Pokémon`
            : `Using ${analysisData.length.toLocaleString()} Pokémon in current subset`;
    }
    document.getElementById("subset-reference-button").disabled = analysisData.length === 0;

    const selectedPrimary = document.getElementById("type-filter").value;
    const selectedSecondary = document.getElementById("secondary-type-filter").value;
    let colorLabel = "Point colors: Primary Type";
    if (selectedPrimary !== "all" && selectedSecondary !== "all") colorLabel = "Point colors: Complementary Type";
    else if (selectedPrimary !== "all") colorLabel = `Point colors: Other Type (if Dualtype), else ${selectedPrimary}`;
    else if (selectedSecondary !== "all") colorLabel = `Point colors: Other Type (if Dualtype), else ${selectedSecondary}`;
    document.getElementById("color-legend-label").textContent = colorLabel;

    document.getElementById("x-axis-label").textContent = standardized
        ? `${xStat} (z-score)`
        : xStat;

    // The scatter and both marginal histograms receive the exact same ranges.
    // This is especially important when the 3σ ellipse expands the Y range.
    const ranges = getDisplayAxisRanges(
        visualData, xStat, yStat, statistics, standardized, pca2, pca6
    );

    const histogramPromises = [
        drawMarginalHistogram("raw-x-histogram", analysisData, xStat, statistics, standardized, "v", ranges.xRange),
        drawMarginalHistogram("raw-y-histogram", analysisData, yStat, statistics, standardized, "h", ranges.yRange)
    ];

    const scatterPromise = drawScatter(
        "raw-scatter", visualData, analysisData, statistics,
        standardized, pca6, pca2, analysisMeans, ranges
    );

    Promise.all([...histogramPromises, scatterPromise])
        .then(() => {
            if (generation !== renderGeneration) return;
            initializePokemonHover();
            initializeChartInteractions("raw-scatter");
            suppressSelectionEvents = false;
        })
        .catch(error => {
            console.error("Chart rendering failed:", error);
            if (generation === renderGeneration) suppressSelectionEvents = false;
        });
}

// =========================================
// CHART INTERACTIONS
// =========================================

function initializeChartInteractions(chartId) {

    const chart = document.getElementById(chartId);

    if (boundCharts.has(chart)) return;

    // -------------------------------------
    // LEGEND CLICK
    // -------------------------------------

    chart.on("plotly_legendclick", eventData => {

        const trace = chart.data[eventData.curveNumber];

        if (!trace) return false;

        const featureKey = trace.meta?.visualFeature;

        // Statistical features.
        if (featureKey) {

            const currentlyVisible =
                trace.visible !== "legendonly" &&
                trace.visible !== false;

            visualFeatureVisibility[featureKey] =
                !currentlyVisible;

            updateChart();

            return false;
        }

        // Pokémon type legend.
        const pokemonType = trace.meta?.pokemonType;

        if (pokemonType) {

            if (hiddenPokemonTypes.has(pokemonType)) {
                hiddenPokemonTypes.delete(pokemonType);
            } else {
                hiddenPokemonTypes.add(pokemonType);
            }

            updateChart();

            return false;
        }

        return false;
    });


    // -------------------------------------
    // BOX / LASSO SELECTION
    // -------------------------------------

    chart.on("plotly_selected", eventData => {

        if (suppressSelectionEvents) return;

        if (!eventData || !eventData.points) return;

        const selectedIds = eventData.points
            .map(point => {

                const custom = chart.data[point.curveNumber]
                    ?.customdata?.[point.pointNumber];

                return Array.isArray(custom)
                    ? custom[11]
                    : null;
            })
            .filter(Number.isInteger);

        selectedPokemonIds = new Set(selectedIds);

        updateChart();
    });


    // -------------------------------------
    // CLEAR SELECTION
    // -------------------------------------

    chart.on("plotly_deselect", () => {

        if (suppressSelectionEvents) return;

        if (selectedPokemonIds === null) return;

        selectedPokemonIds = null;

        updateChart();
    });

    boundCharts.add(chart);
}


// =========================================
// POKEMON HOVER CARD
// =========================================

function initializePokemonHover() {

    const chart = document.getElementById("raw-scatter");

    if (chart._pokemonHoverInitialized) return;

    chart._pokemonHoverInitialized = true;

    const container = chart.parentElement;

    const card = document.getElementById("pokemon-hover-card");

    const image = document.getElementById("hover-pokemon-image");
    const name = document.getElementById("hover-pokemon-name");
    const number = document.getElementById("hover-pokemon-number");
    const types = document.getElementById("hover-pokemon-types");
    const total = document.getElementById("hover-pokemon-total");

    chart.on("plotly_hover", event => {

        const point = event.points[0];
        const pokemon = point.customdata;

        if (!pokemon || !Array.isArray(pokemon)) return;

        image.src = pokemon[9];
        name.textContent = point.text;
        number.textContent = `Pokédex #${pokemon[10]}`;

        const typeNames = [pokemon[0], pokemon[1]].filter(Boolean);

        types.replaceChildren(
            ...typeNames.map(type => {

                const badge = document.createElement("span");

                badge.className = "pokemon-type-badge";
                badge.textContent = type.toUpperCase();

                badge.style.backgroundColor =
                    palettes.types[type] || "#777777";

                return badge;
            })
        );

        total.textContent = `Total Stats: ${pokemon[2]}`;

        const x = chart._fullLayout.xaxis.l2p(point.x) +
                  chart._fullLayout.margin.l;

        const y = chart._fullLayout.yaxis.l2p(point.y) +
                  chart._fullLayout.margin.t;

        const chartRect = chart.getBoundingClientRect();
        const containerRect = container.getBoundingClientRect();

        const offsetX = chartRect.left - containerRect.left;
        const offsetY = chartRect.top - containerRect.top;

        const cardWidth = card.offsetWidth;
        const cardHeight = card.offsetHeight;

        let left = offsetX + x + 15;
        let top = offsetY + y - cardHeight / 2;

        if (left + cardWidth > container.clientWidth) {
            left = offsetX + x - cardWidth - 15;
        }

        if (top < 0) {
            top = 5;
        }

        if (top + cardHeight > container.clientHeight) {
            top = container.clientHeight - cardHeight - 5;
        }

        card.style.left = `${left}px`;
        card.style.top = `${top}px`;
        card.style.display = "block";
    });

    chart.on("plotly_unhover", () => {
        card.style.display = "none";
    });
}


// =========================================
// RESET FILTERS
// =========================================

function resetFilters() {

    document.getElementById("type-filter").value = "all";
    document.getElementById("secondary-type-filter").value = "all";
    document.getElementById("type-count-filter").value = "all";

    document.getElementById("min-total").value = 0;
    document.getElementById("min-total-value").textContent = "0";

    document.getElementById("search").value = "";

    document.getElementById("x-axis").value = "Attack";
    document.getElementById("y-axis").value = "Speed";
    isStandardizedView = false;
    document.getElementById("raw-view-button").classList.add("active");
    document.getElementById("raw-view-button").setAttribute("aria-pressed", "true");
    document.getElementById("standard-view-button").classList.remove("active");
    document.getElementById("standard-view-button").setAttribute("aria-pressed", "false");
    document.getElementById("view-description").textContent = "Original Pokémon base-stat values";

    hiddenPokemonTypes.clear();
    selectedPokemonIds = null;

    // Reset the statistical reference population to the complete Pokédex.
    referencePopulationMode = "full";
    document.getElementById("full-reference-button").classList.add("active");
    document.getElementById("full-reference-button").setAttribute("aria-pressed", "true");
    document.getElementById("subset-reference-button").classList.remove("active");
    document.getElementById("subset-reference-button").setAttribute("aria-pressed", "false");
    standardizationReference = calculateStandardization(pokemonData);
    standardizationReferenceInfo = {
        label: "Full dataset",
        count: pokemonData.length
    };

    // Preserve statistical feature visibility.
    updateChart();
}


// =========================================
// START
// =========================================

loadDashboardData();
