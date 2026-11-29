
// =========================================
// POKEMON STATS — STAT LAB
// =========================================

let pokemonData = [];
let palettes = {};

// Statistical feature visibility.
// All statistical features start hidden.
const visualFeatureVisibility = {
    linearFit: false,
    pcaEllipse1: false,
    pcaEllipse2: false,
    pcaEllipse3: false,
    pcaAxis1: false,
    pcaAxis2: false
};

// Track type visibility independently of the data.
const hiddenPokemonTypes = new Set();

// null = no active selection.
// Set = only Pokémon in this set are included.
let selectedPokemonIds = null;

// Each Pokémon record receives a unique row ID.
// Do not use pokemon_id: some forms intentionally share IDs.
const pokemonRowIds = new WeakMap();

// Prevent duplicate Plotly event listeners.
const boundChartInteractions = new WeakSet();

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

const DEFAULT_FILTERS = {
    type: "all",
    minTotal: 0,
    search: ""
};


// =========================================
// LOAD DATA
// =========================================

async function loadDashboardData() {
    try {
        const [pokemonResponse, colorsResponse] = await Promise.all([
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

        // Assign a unique identity to every row.
        pokemonData.forEach((pokemon, index) => {
            pokemonRowIds.set(pokemon, index);
        });

        document.getElementById("chart").textContent = "";

        console.log(`Loaded ${pokemonData.length} Pokémon.`);
        console.log("Loaded color palettes:", palettes);

        initializeDashboard();

    } catch (error) {
        console.error("Dashboard loading failed:", error);

        document.getElementById("chart").textContent =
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

    // Primary type
    populateSelect("type-filter", types, true);
    document.getElementById("type-filter").value = "all";

    // Secondary type
    populateSelect("secondary-type-filter", types);
    document.getElementById("secondary-type-filter").add(
        new Option("Any Secondary Type", "all"),
        0
    );

    document.getElementById("type-filter").value = "all";
    document.getElementById("secondary-type-filter").value = "all";
    document.getElementById("type-count-filter").value = "all";

    document.getElementById("secondary-type-filter")
        .addEventListener("change", updateChart);

    document.getElementById("type-count-filter")
        .addEventListener("change", updateChart);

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

    document.getElementById("type-filter").addEventListener(
        "change",
        updateChart
    );

    document.getElementById("x-axis").addEventListener(
        "change",
        updateChart
    );

    document.getElementById("y-axis").addEventListener(
        "change",
        updateChart
    );

    document.getElementById("chart-mode").addEventListener(
        "change",
        updateChart
    );

    document.getElementById("reset-button").addEventListener(
        "click",
        resetFilters
    );

    updateChart();
}


// =========================================
// POKEMON DISPLAY TYPE
// =========================================

// Determine which type controls a Pokémon's
// marker color and legend membership.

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
// POKEMON HOVER CARD
// =========================================

function initializePokemonHover() {

    const chart = document.getElementById("chart");

    if (chart._pokemonHoverInitialized) return;

    chart._pokemonHoverInitialized = true;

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

        const cardWidth = card.offsetWidth;
        const cardHeight = card.offsetHeight;

        let left = x + 15;
        let top = y - cardHeight / 2;

        if (left + cardWidth > chart.clientWidth) {
            left = x - cardWidth - 15;
        }

        if (top < 0) {
            top = 5;
        }

        if (top + cardHeight > chart.clientHeight) {
            top = chart.clientHeight - cardHeight - 5;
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
// CHART INTERACTIONS
// =========================================

function initializeChartInteractions() {

    const chart = document.getElementById("chart");

    if (boundChartInteractions.has(chart)) return;

    // -------------------------------------
    // LEGEND CLICK
    // -------------------------------------

    chart.on("plotly_legendclick", eventData => {

        const trace = chart.data[eventData.curveNumber];

        if (!trace) return false;

        // Statistical feature visibility.
        const featureKey = trace.meta?.visualFeature;

        if (featureKey) {

            const currentlyVisible =
                trace.visible !== "legendonly" &&
                trace.visible !== false;

            visualFeatureVisibility[featureKey] =
                !currentlyVisible;

            updateChart();

            // Prevent Plotly from independently toggling
            // the old trace while we rebuild the chart.
            return false;
        }

        // Pokémon type visibility.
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

        if (!eventData || !eventData.points) return;

        const selectedIds = eventData.points
            .map(point => {

                // Retrieve the stable row ID from customdata.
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

        if (selectedPokemonIds === null) return;

        selectedPokemonIds = null;

        updateChart();
    });

    boundChartInteractions.add(chart);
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
// FILTER DATA — VISUAL DATA
// =========================================

// These are the ordinary dashboard filters.
// This dataset is the starting point for the scatter plot.
//
// Type legend visibility and box/lasso selection
// are applied separately.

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

// Analysis data is a subset of visual data.
//
// A Pokémon is included only when:
// 1. It passes the ordinary dashboard filters.
// 2. Its displayed type is visible in the legend.
// 3. It belongs to the active box/lasso selection,
//    if one exists.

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
// UPDATE DASHBOARD
// =========================================

function updateChart() {

    // Dataset 1: ordinary filters only.
    const visualData = getFilteredPokemon();

    // Dataset 2: visual data minus hidden types
    // and Pokémon outside the active selection.
    const analysisData = getAnalysisPokemon(visualData);

    // Summary metrics describe the effective analysis set.
    updateMetrics(analysisData);

    const mode = document.getElementById("chart-mode").value;

    if (mode === "histogram") {

        // Histogram uses the effective analysis dataset.
        drawHistogram(analysisData);

    } else {

        // Scatter plot retains visualData so that hidden
        // types and unselected Pokémon can be restored.
        drawScatter(visualData, analysisData);
    }
}


// =========================================
// SUMMARY METRICS
// =========================================

function updateMetrics(data) {

    document.getElementById("count-visible").textContent =
        data.length.toLocaleString();

    document.getElementById("dataset-count").textContent =
        pokemonData.length.toLocaleString();

    if (data.length === 0) {
        document.getElementById("average-total").textContent = "—";
        document.getElementById("top-stat").textContent = "—";
        return;
    }

    const average = data.reduce(
        (sum, pokemon) => sum + pokemon.total,
        0
    ) / data.length;

    document.getElementById("average-total").textContent =
        average.toFixed(1);

    const averages = STAT_COLUMNS.slice(1).map(stat => ({
        stat,
        value: data.reduce(
            (sum, pokemon) => sum + pokemon[STAT_FIELDS[stat]],
            0
        ) / data.length
    }));

    averages.sort((a, b) => b.value - a.value);

    document.getElementById("top-stat").textContent =
        averages[0].stat;
}


// =========================================
// LINEAR REGRESSION
// =========================================

function calculateLinearRegression(data, xStat, yStat) {

    const xField = STAT_FIELDS[xStat];
    const yField = STAT_FIELDS[yStat];

    const points = data
        .map(p => ({
            x: Number(p[xField]),
            y: Number(p[yField])
        }))
        .filter(p => Number.isFinite(p.x) && Number.isFinite(p.y));

    if (points.length < 2) return null;

    const meanX = points.reduce((s, p) => s + p.x, 0) / points.length;
    const meanY = points.reduce((s, p) => s + p.y, 0) / points.length;

    const ssX = points.reduce((s, p) => s + (p.x - meanX) ** 2, 0);
    const ssY = points.reduce((s, p) => s + (p.y - meanY) ** 2, 0);

    const covariance = points.reduce(
        (s, p) => s + (p.x - meanX) * (p.y - meanY),
        0
    );

    if (ssX === 0) return null;

    const slope = covariance / ssX;
    const intercept = meanY - slope * meanX;

    const minX = Math.min(...points.map(p => p.x));
    const maxX = Math.max(...points.map(p => p.x));

    const r = ssY === 0
        ? null
        : covariance / Math.sqrt(ssX * ssY);

    return {
        x: [minX, maxX],
        y: [
            slope * minX + intercept,
            slope * maxX + intercept
        ],
        slope,
        intercept,
        r
    };
}


// =========================================
// PRINCIPAL COMPONENT ANALYSIS
// =========================================

function calculatePCA(data, xStat, yStat) {

    const xField = STAT_FIELDS[xStat];
    const yField = STAT_FIELDS[yStat];

    const points = data
        .map(p => ({
            x: Number(p[xField]),
            y: Number(p[yField])
        }))
        .filter(p => Number.isFinite(p.x) && Number.isFinite(p.y));

    if (points.length < 2) return null;

    const meanX = points.reduce((s, p) => s + p.x, 0) / points.length;
    const meanY = points.reduce((s, p) => s + p.y, 0) / points.length;

    // Sample covariance matrix.
    const divisor = points.length - 1;

    const varianceX = points.reduce(
        (s, p) => s + (p.x - meanX) ** 2, 0
    ) / divisor;

    const varianceY = points.reduce(
        (s, p) => s + (p.y - meanY) ** 2, 0
    ) / divisor;

    const covariance = points.reduce(
        (s, p) => s + (p.x - meanX) * (p.y - meanY), 0
    ) / divisor;

    // Eigenvalues of the 2 × 2 covariance matrix.
    const trace = varianceX + varianceY;

    const discriminant = Math.sqrt(
        (varianceX - varianceY) ** 2 +
        4 * covariance ** 2
    );

    const lambda1 = Math.max(0, (trace + discriminant) / 2);
    const lambda2 = Math.max(0, (trace - discriminant) / 2);

    // Principal eigenvector direction.
    const theta = 0.5 * Math.atan2(
        2 * covariance,
        varianceX - varianceY
    );

    const eigenvector1 = {
        x: Math.cos(theta),
        y: Math.sin(theta)
    };

    const eigenvector2 = {
        x: -Math.sin(theta),
        y: Math.cos(theta)
    };

    const totalVariance = lambda1 + lambda2;

    return {
        center: { x: meanX, y: meanY },

        eigenvalues: [lambda1, lambda2],

        eigenvectors: [eigenvector1, eigenvector2],

        explainedVariance: totalVariance > 0
            ? [
                lambda1 / totalVariance,
                lambda2 / totalVariance
            ]
            : [0, 0],

        pointCount: points.length
    };
}


// =========================================
// PCA OVERLAY TRACES
// =========================================

function createPCAOverlayTraces(pca) {

    if (!pca) return [];

    const {
        center,
        eigenvalues,
        eigenvectors,
        explainedVariance
    } = pca;

    const [lambda1, lambda2] = eigenvalues;
    const [v1, v2] = eigenvectors;

    if (lambda1 <= 0) return [];

    const radius1 = Math.sqrt(lambda1);
    const radius2 = Math.sqrt(lambda2);

    const traces = [];

    function makeEllipse(scale) {

        const ellipseX = [];
        const ellipseY = [];

        const steps = 100;

        for (let i = 0; i <= steps; i++) {

            const angle = (2 * Math.PI * i) / steps;

            const a = scale * radius1 * Math.cos(angle);
            const b = scale * radius2 * Math.sin(angle);

            ellipseX.push(
                center.x + a * v1.x + b * v2.x
            );

            ellipseY.push(
                center.y + a * v1.y + b * v2.y
            );
        }

        return {
            meta: { visualFeature: `pcaEllipse${scale}` },

            x: ellipseX,
            y: ellipseY,

            mode: "lines",
            type: "scatter",
            legend: "legend2",

            name: `${scale}σ Variation Ellipse`,

            line: {
                color: "#F59E0B",
                width: scale === 3 ? 2.5 : 1.5,
                dash: scale === 1 ? "dot" :
                      scale === 2 ? "dash" : "solid"
            },

            fill: "toself",
            fillcolor: "rgba(245, 158, 11, 0.025)",

            hoverinfo: "skip"
        };
    }

    traces.push(makeEllipse(3));
    traces.push(makeEllipse(2));
    traces.push(makeEllipse(1));

    function makeAxis(
        vector,
        radius,
        name,
        color,
        variance,
        featureKey
    ) {

        return {
            meta: { visualFeature: featureKey },

            x: [
                center.x - 3 * radius * vector.x,
                center.x + 3 * radius * vector.x
            ],

            y: [
                center.y - 3 * radius * vector.y,
                center.y + 3 * radius * vector.y
            ],

            mode: "lines",
            type: "scatter",
            legend: "legend2",

            name: `${name} (${(variance * 100).toFixed(1)}%)`,

            line: {
                color,
                width: 2.5,
                dash: "dash"
            },

            hoverinfo: "skip"
        };
    }

    traces.push(
        makeAxis(
            v1,
            radius1,
            "PC1",
            "#F59E0B",
            explainedVariance[0],
            "pcaAxis1"
        )
    );

    traces.push(
        makeAxis(
            v2,
            radius2,
            "PC2",
            "#A78BFA",
            explainedVariance[1],
            "pcaAxis2"
        )
    );

    return traces;
}


// =========================================
// SCATTER PLOT
// =========================================

function drawScatter(visualData, analysisData) {

    const xStat = document.getElementById("x-axis").value;
    const yStat = document.getElementById("y-axis").value;

    const selectedPrimary =
        document.getElementById("type-filter").value;

    const selectedSecondary =
        document.getElementById("secondary-type-filter").value;


    // -------------------------------------
    // COLOR EXPLANATION
    // -------------------------------------

    let colorLabel = "Point colors: Primary Type";

    if (
        selectedPrimary !== "all" &&
        selectedSecondary !== "all"
    ) {
        colorLabel = "Point colors: Complementary Type";

    } else if (selectedPrimary !== "all") {
        colorLabel =
            "Point colors: Other Type (if Dualtype), else " +
            `${selectedPrimary} (if Singletype)`;

    } else if (selectedSecondary !== "all") {
        colorLabel =
            "Point colors: Other Type (if Dualtype), else " +
            `${selectedSecondary} (if Singletype)`;
    }

    document.getElementById("color-legend-label").textContent =
        colorLabel;


    // -------------------------------------
    // GROUP VISUAL DATA BY DISPLAY TYPE
    // -------------------------------------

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


    // -------------------------------------
    // CREATE POKEMON TRACES
    // -------------------------------------

    const traces = Object.entries(typeGroups).map(
        ([type, pokemon]) => {

            const trace = {

                meta: {
                    traceRole: "pokemonType",
                    pokemonType: type
                },

                x: pokemon.map(p => p[STAT_FIELDS[xStat]]),
                y: pokemon.map(p => p[STAT_FIELDS[yStat]]),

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

                    // Unique row identity for box/lasso selection.
                    pokemonRowIds.get(p)
                ]),

                mode: "markers",
                type: "scatter",

                name: type,
                legend: "legend",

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


            // ---------------------------------
            // RESTORE TYPE VISIBILITY
            // ---------------------------------

            if (hiddenPokemonTypes.has(type)) {
                trace.visible = "legendonly";
            }


            // ---------------------------------
            // RESTORE ACTIVE SELECTION
            // ---------------------------------

            if (selectedPokemonIds !== null) {

                const selectedPoints = [];

                pokemon.forEach((p, index) => {

                    const rowId = pokemonRowIds.get(p);

                    if (selectedPokemonIds.has(rowId)) {
                        selectedPoints.push(index);
                    }
                });

                trace.selectedpoints = selectedPoints;

                // Selected markers remain visible.
                trace.selected = {
                    marker: {
                        opacity: 0.8
                    }
                };

                // Unselected markers disappear visually,
                // but remain in the underlying trace.
                trace.unselected = {
                    marker: {
                        opacity: 0
                    }
                };
            }

            return trace;
        }
    );


    // -------------------------------------
    // LINEAR REGRESSION
    // -------------------------------------

    // IMPORTANT:
    // Regression uses analysisData, not visualData.

    const regression = calculateLinearRegression(
        analysisData,
        xStat,
        yStat
    );

    if (regression) {

        const correlationLabel = regression.r === null
            ? "r = undefined"
            : `r = ${regression.r.toFixed(3)}`;

        traces.push({

            legend: "legend2",

            meta: { visualFeature: "linearFit" },

            x: regression.x,
            y: regression.y,

            mode: "lines",
            type: "scatter",

            name: `Linear Fit (${correlationLabel})`,

            line: {
                color: "#FF5555",
                width: 4,
                dash: "solid"
            },

            opacity: 0.7,

            hoverinfo: "skip"
        });
    }


    // -------------------------------------
    // PRINCIPAL COMPONENT ANALYSIS
    // -------------------------------------

    // IMPORTANT:
    // PCA also uses analysisData.

    const pca = calculatePCA(
        analysisData,
        xStat,
        yStat
    );

    if (pca) {
        traces.push(
            ...createPCAOverlayTraces(pca)
        );
    }


    // -------------------------------------
    // RESTORE STATISTICAL FEATURE VISIBILITY
    // -------------------------------------

    traces.forEach(trace => {

        const featureKey = trace.meta?.visualFeature;

        if (featureKey) {

            trace.visible = visualFeatureVisibility[featureKey]
                ? true
                : "legendonly";
        }
    });


    // -------------------------------------
    // PLOT LAYOUT
    // -------------------------------------

    const layout = {

        autosize: true,

        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",

        font: {
            color: "#c5d0de",
            family: "Manrope, sans-serif"
        },

        margin: {
            l: 55,
            r: 25,
            t: 20,
            b: 125
        },

        xaxis: {
            title: xStat,
            gridcolor: "#29394f",
            zerolinecolor: "#29394f"
        },

        yaxis: {
            title: yStat,
            gridcolor: "#29394f",
            zerolinecolor: "#29394f"
        },

        legend: {
            title: {
                text: "Pokémon Types"
            },

            orientation: "h",
            x: 0,
            y: -0.18,

            bgcolor: "rgba(0,0,0,0)",

            font: {
                color: "#c5d0de",
                size: 11
            }
        },

        legend2: {
            title: {
                text: "Statistical Analysis"
            },

            orientation: "h",
            x: 0,
            y: -0.38,

            bgcolor: "rgba(0,0,0,0)",

            font: {
                color: "#c5d0de",
                size: 11
            }
        },

        hoverlabel: {
            bgcolor: "#152338",
            bordercolor: "#65d6d1",

            font: {
                color: "#ffffff"
            }
        }
    };


    // -------------------------------------
    // RENDER SCATTER PLOT
    // -------------------------------------

    Plotly.react("chart", traces, layout, {

        responsive: true,
        displaylogo: false,

        // Enable box and lasso selection tools.
        modeBarButtonsToAdd: [
            "select2d",
            "lasso2d"
        ]

    }).then(() => {

        initializePokemonHover();
        initializeChartInteractions();

    });
}


// =========================================
// HISTOGRAM
// =========================================

function drawHistogram(data) {

    const stat = document.getElementById("x-axis").value;

    const trace = {

        x: data.map(p => p[STAT_FIELDS[stat]]),

        type: "histogram",

        marker: {
            color: "#65d6d1",

            line: {
                color: "#152338",
                width: 1
            }
        },

        hovertemplate:
            stat + ": %{x}<br>" +
            "Count: %{y}<extra></extra>"
    };

    const layout = {

        autosize: true,

        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",

        font: {
            color: "#c5d0de"
        },

        xaxis: {
            title: stat,
            gridcolor: "#29394f"
        },

        yaxis: {
            title: "Number of Pokémon",
            gridcolor: "#29394f"
        },

        margin: {
            l: 55,
            r: 25,
            t: 20,
            b: 55
        },

        bargap: 0.08
    };

    Plotly.react("chart", [trace], layout, {
        responsive: true,
        displaylogo: false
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

    document.getElementById("chart-mode").value = "scatter";

    // Reset interactive chart filters too.
    hiddenPokemonTypes.clear();
    selectedPokemonIds = null;

    // Statistical feature visibility remains unchanged,
    // matching the existing reset behavior.

    updateChart();
}


// =========================================
// START
// =========================================

loadDashboardData();
