
// =========================================
// POKEMON STATS — STAT LAB
// =========================================

let pokemonData = [];
let palettes = {};

// Statistical feature visibility.
const visualFeatureVisibility = {
    linearFit: true,
    meanX: true,
    meanY: true,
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
const filterUndoStack = [];
const filterRedoStack = [];
let lastFilterSnapshot = null;
let applyingFilterHistory = false;
const FILTER_HISTORY_LIMIT = 60;

const pokemonRowIds = new WeakMap();

const boundCharts = new WeakSet();

let suppressSelectionEvents = false;
let renderGeneration = 0;
let isStandardizedView = false;
let scatterLayerMode = "points";
let referencePopulationMode = "subset";
let standardizationMethod = "sample";
let activeExplorerPage = "single-variable-explorer";

const EXPLORER_PAGE_IDS = new Set([
    "pokemon-profile-explorer",
    "single-pokemon-explorer",
    "single-variable-explorer",
    "single-categorical-explorer",
    "quantitative-explorer",
    "categorical-explorer",
    "mixed-explorer",
    "facetgrid",
    "pairplot"
]);

function initializeFilterTabs() {
    const tabs = [...document.querySelectorAll("[data-filter-tab]")];
    const activate = key => {
        tabs.forEach(tab => {
            const selected = tab.dataset.filterTab === key;
            tab.classList.toggle("active", selected);
            tab.setAttribute("aria-selected", String(selected));
            const panel = document.querySelector('[data-filter-panel="' + tab.dataset.filterTab + '"]');
            if (panel) { panel.hidden = !selected; panel.classList.toggle("active", selected); }
        });
        const panel = document.querySelector('[data-filter-panel="' + key + '"]');
        panel?.querySelectorAll(".js-filter-placeholder").forEach(node => node.remove());
    };
    tabs.forEach(tab => tab.addEventListener("click", () => activate(tab.dataset.filterTab)));
    activate("type");
}

function initializeFilterPanelResize() {
    const layout = document.querySelector('.stat-lab-layout');
    const panel = layout?.querySelector('.control-panel');
    const handle = layout?.querySelector('.filter-resize-handle');
    if (!layout || !panel || !handle) return;
    const minWidth = 220, maxWidth = 480, storageKey = 'pokemon-stat-lab-filter-width';
    const applyWidth = value => {
        const bounded = Math.max(minWidth, Math.min(maxWidth, value));
        layout.style.setProperty('--filter-panel-width', bounded + 'px');
        handle.setAttribute('aria-valuenow', String(Math.round(bounded)));
        return bounded;
    };
    let width = 280;
    try { const saved = Number(localStorage.getItem(storageKey)); if (Number.isFinite(saved) && saved > 0) width = saved; } catch (_) {}
    width = applyWidth(width);
    let pointerX = 0, startWidth = width;
    const onPointerMove = event => { width = applyWidth(startWidth + event.clientX - pointerX); };
    const stopDragging = () => {
        if (!handle.classList.contains('is-dragging')) return;
        handle.classList.remove('is-dragging');
        document.body.style.removeProperty('cursor');
        document.body.style.removeProperty('user-select');
        try { localStorage.setItem(storageKey, String(width)); } catch (_) {}
        window.removeEventListener('pointermove', onPointerMove);
        window.removeEventListener('pointerup', stopDragging);
        window.removeEventListener('pointercancel', stopDragging);
    };
    handle.addEventListener('pointerdown', event => {
        if (window.matchMedia('(max-width: 800px)').matches) return;
        event.preventDefault();
        pointerX = event.clientX;
        startWidth = panel.getBoundingClientRect().width;
        handle.classList.add('is-dragging');
        document.body.style.cursor = 'col-resize';
        document.body.style.userSelect = 'none';
        window.addEventListener('pointermove', onPointerMove);
        window.addEventListener('pointerup', stopDragging);
        window.addEventListener('pointercancel', stopDragging);
    });
    handle.addEventListener('keydown', event => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
        event.preventDefault();
        width = applyWidth(panel.getBoundingClientRect().width + (event.key === 'ArrowRight' ? 16 : -16));
        try { localStorage.setItem(storageKey, String(width)); } catch (_) {}
    });
}

function initializeExplorerNavigation() {
    const applyPage = (shouldRender = true) => {
        const requested = window.location.hash.slice(1);
        activeExplorerPage = EXPLORER_PAGE_IDS.has(requested)
            ? requested
            : "pokemon-profile-explorer";

        document.querySelectorAll(".analysis-content > section[id]").forEach(section => {
            section.hidden = section.id !== activeExplorerPage;
        });
        document.querySelectorAll(".topbar nav a").forEach(link => {
            if (link.hash.slice(1) === activeExplorerPage) {
                link.setAttribute("aria-current", "page");
            } else {
                link.removeAttribute("aria-current");
            }
        });

        if (!window.location.hash) {
            window.history.replaceState(null, "", window.location.pathname + window.location.search + "#" + activeExplorerPage);
        }
        if (shouldRender) updateChart();
    };

    window.addEventListener("hashchange", () => applyPage(true));
    applyPage(false);
}

let standardizationReference = null;
let standardizationReferenceInfo = {
    label: "Full dataset",
    count: 0
};


// =========================================
// STAT DEFINITIONS
// =========================================

const STAT_FIELDS = { ...BASE_STAT_FIELDS, ...CALCULATED_STAT_FIELDS };

const STAT_COLUMNS = Object.keys(STAT_FIELDS);
const STAT_DISPLAY_LABELS = {};
function statDisplayLabel(stat) { return STAT_DISPLAY_LABELS[stat] || stat; }

// Mean Stats is derived from the six base stats.
// PCA itself uses only these six features.
const PCA_FEATURES = Object.keys(BASE_STAT_FIELDS).filter(stat => stat !== "Mean Stats");

const PC_COLORS = [
    "#BB70F3",
    "#647AEF",
    "#68BEF3",
    "#F28062",
    "#CFBA6E",
    "#74EC8F"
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

        populateCalculatedPokemonStats(pokemonData);

        pokemonData.forEach((pokemon, index) => {
            pokemonRowIds.set(pokemon, index);
        });

        console.log(`Loaded ${pokemonData.length} Pokémon.`);

        initializeDashboard();

    } catch (error) {

        console.error("Dashboard loading or initialization failed:", error);

        const errorMessage = error instanceof Error ? error.message : String(error);
        document.getElementById("raw-scatter").textContent =
            "Dashboard failed to initialize: " + errorMessage +
            ". Open the browser console for the full error.";
    }
}


// =========================================
// INITIALIZATION
// =========================================

function initializeDashboard() {

    addQuantitativeStatOptions(document.getElementById("x-axis"));
    addQuantitativeStatOptions(document.getElementById("y-axis"));

    document.getElementById("x-axis").value = "Attack";
    document.getElementById("y-axis").value = "Defense";

    const types = Object.keys(palettes.types)
        .filter(type => type[0] === type[0].toUpperCase())
        .sort();

    populateCheckboxGroup("pokemon-type-filter", types.map(type => ({ value: type, label: type })));
    document.getElementById("clear-pokemon-types").addEventListener("click", () => {
        const buttons = [...document.querySelectorAll("#pokemon-type-filter .filter-chip")];
        const allActive = buttons.every(button => button.getAttribute("aria-pressed") === "true");
        buttons.forEach(button => button.setAttribute("aria-pressed", String(!allActive)));
        syncPokemonTypeToggleButton();
        updateChart();
    });
    syncPokemonTypeToggleButton();
    populateCheckboxFilters();
    populateCheckboxGroup("type-count-filter", [{ value: "1", label: "Single Type" }, { value: "2", label: "Dual Type" }]);
    populateEvolutionFormFilters();
    populateParadoxFilter();
    populateUltraBeastFilter();
    populateNumberOfFormsFilter();
    populateStatsRangeFilters();
    ["pokemon-type-filter", "type-count-filter", "evolution-stage-filter", "legendary-filter", "paradox-filter", "ultra-beast-filter", "number-of-forms-filter", "regional-form-filter", "evolution-form-filter"].forEach(id => {
        document.getElementById(id).addEventListener("change", updateChart);
    });
    document.getElementById("color-by").addEventListener("change", updateChart);
    document.getElementById("quantitative-plot-type").addEventListener("change", updateChart);

    ["x-axis", "y-axis"].forEach(id => {
        document.getElementById(id).addEventListener("change", updateChart);
    });

    document.getElementById("search").addEventListener(
        "input",
        updateChart
    );

    document.getElementById("reset-button").addEventListener(
        "click",
        resetFilters
    );
    document.getElementById("undo-filter-button").addEventListener("click", undoFilterChange);
    document.getElementById("redo-filter-button").addEventListener("click", redoFilterChange);

    document.querySelectorAll("[data-reference-population]").forEach(button => {
        button.addEventListener("click", () => setReferencePopulationMode(button.dataset.displayScale));
    });
    document.querySelectorAll("[data-display-scale]").forEach(button => {
        button.addEventListener("click", () => setDisplayMode(button.dataset.displayScale === "raw" ? false : true, button.dataset.displayScale));
    });

    document.getElementById("raw-view-button").addEventListener("click", () => {
        setDisplayMode(false);
    });

    document.getElementById("standard-view-button").addEventListener("click", () => setDisplayMode(true, "sample"));
    document.getElementById("raw-view-button-population")?.addEventListener("click", () => setDisplayMode("population"));
    [
        ["mixed-raw-view-button", false], ["mixed-z-view-button", true],
        ["facet-raw-view-button", false], ["facet-z-view-button", true],
        ["pairplot-raw-view-button", false], ["pairplot-z-view-button", true]
    ].forEach(([id, standardized]) => {
        document.getElementById(id)?.addEventListener("click", () => setDisplayMode(standardized, "sample"));
    });
    ["single-raw-view-button-population","single-profile-raw-view-button-population","mixed-raw-view-button-population","facet-raw-view-button-population","pairplot-raw-view-button-population"].forEach(id => document.getElementById(id)?.addEventListener("click", () => setDisplayMode("population")));

    document.getElementById("points-layer-button").addEventListener("click", () => {
        setScatterLayerMode("points");
    });
    document.getElementById("centroids-layer-button").addEventListener("click", () => {
        setScatterLayerMode("centroids");
    });
    // Initial reference is the complete dataset.
    standardizationReference = calculateStandardization(pokemonData);
    standardizationReferenceInfo = {
        label: "Full dataset",
        count: pokemonData.length
    };

    initializeCategoricalExplorer();
    initializeExplorerNavigation();
    initializeFilterTabs();
    initializeFilterPanelResize();
    lastFilterSnapshot = captureFilterSnapshot();
    updateFilterHistoryButtons();
    updateChart();
}


function setDisplayMode(standardized, method = "sample") {
    const nextMethod = standardized === "population" ? "population" : method;
    const nextStandardized = standardized === "population" ? true : Boolean(standardized);
    if (isStandardizedView === nextStandardized && (!nextStandardized || standardizationMethod === nextMethod)) return;
    isStandardizedView = nextStandardized;
    if (nextStandardized) standardizationMethod = nextMethod;

    const groups = [
        ["raw-view-button","standard-view-button","raw-view-button-population"],
        ["single-raw-view-button","single-z-view-button","single-raw-view-button-population"],
        ["single-profile-raw-view-button","single-profile-z-view-button","single-profile-raw-view-button-population"],
        ["mixed-raw-view-button","mixed-z-view-button","mixed-raw-view-button-population"],
        ["facet-raw-view-button","facet-z-view-button","facet-raw-view-button-population"],
        ["pairplot-raw-view-button","pairplot-z-view-button","pairplot-raw-view-button-population"]
    ];
    groups.forEach(([rawId,sampleId,populationId]) => {
        [[rawId,!nextStandardized],[sampleId,nextStandardized&&nextMethod==="sample"],[populationId,nextStandardized&&nextMethod==="population"]].forEach(([id,active]) => {
            const button=document.getElementById(id);
            if(button){button.classList.toggle("active",active);button.setAttribute("aria-pressed",String(active));}
        });
    });
    const description=document.getElementById("view-description");
    if(description) description.textContent=!nextStandardized?"Original Pokémon base-stat values":nextMethod==="sample"?"Z-scores using sample standard deviation":"Z-scores using population standard deviation";
    updateChart();
}

function setScatterLayerMode(mode) {
    if (!["points", "centroids"].includes(mode)) return;
    scatterLayerMode = mode;

    const buttons = {
        points: "points-layer-button",
        centroids: "centroids-layer-button"
    };
    Object.entries(buttons).forEach(([key, id]) => {
        const button = document.getElementById(id);
        const active = key === mode;
        button.classList.toggle("active", active);
        button.setAttribute("aria-pressed", String(active));
    });

    updateChart();
}


// =========================================
// SELECT HELPER
// =========================================

function populateSelect(elementId, options) {
    const select = document.getElementById(elementId);
    select.replaceChildren();
    options.forEach(option => select.add(new Option(statDisplayLabel(option), option)));
}

function getSelectedPokemonTypes() {
    return getCheckedFilterValues("pokemon-type-filter");
}


// =========================================
// POKEMON DISPLAY TYPE
// =========================================

function getDisplayType(pokemon) {
    const type1 = pokemon.type_1;
    const type2 = pokemon.type_2;
    const selectedTypes = getSelectedPokemonTypes();

    // When exactly one type is actively selected, use the other type for
    // dual-type Pokémon. Otherwise retain the primary type as the default.
    if (selectedTypes.length === 1 && type2) {
        if (type1 === selectedTypes[0]) return type2;
        if (type2 === selectedTypes[0]) return type1;
    }
    return type1 || type2 || "Unknown";
}
function populateCheckboxGroup(containerId, options) {
    const root = document.getElementById(containerId);
    root.replaceChildren();
    root.style.setProperty("--filter-option-count", String(options.length));
    const regionalColors=containerId==="regional-form-filter"
        ? new Map(options.map((option,index)=>[option.value,CATEGORY_COLORS[index % CATEGORY_COLORS.length]]))
        : null;
    options.forEach((option, index) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "filter-chip";
        button.dataset.value = option.value;
        button.textContent = option.label;
        button.setAttribute("aria-pressed", "true");
        if (containerId === "pokemon-type-filter") {
            const color = palettes?.types?.[option.value] || "#64748b";
            button.style.backgroundColor = color;
            button.style.borderColor = color;
            button.style.color = "#ffffff";
        } else {
            const color = containerId === "regional-form-filter"
                ? (regionalColors?.get(option.value) || CATEGORY_COLORS[index % CATEGORY_COLORS.length])
                : (option.value === "none" ? "#0072B2" : CATEGORY_COLORS[index % CATEGORY_COLORS.length]);
            button.style.setProperty("--filter-choice-color", color);
            button.style.backgroundColor = color;
            button.style.borderColor = color;
            button.style.color = "#ffffff";
        }
        button.addEventListener("click", () => {
            const active = button.getAttribute("aria-pressed") === "true";
            button.setAttribute("aria-pressed", String(!active));
            if (containerId === "pokemon-type-filter") syncPokemonTypeToggleButton();
            updateChart();
        });
        root.appendChild(button);
    });
}
function syncFilterChipGroup(root) {
    const choices = [...root.querySelectorAll(".filter-chip")];
    root.dataset.activeCount = String(choices.filter(button => button.getAttribute("aria-pressed") === "true").length);
}
function syncPokemonTypeToggleButton() {
    const button = document.getElementById("clear-pokemon-types");
    const choices = [...document.querySelectorAll("#pokemon-type-filter .filter-chip")];
    if (!button || !choices.length) return;
    const allActive = choices.every(choice => choice.getAttribute("aria-pressed") === "true");
    button.textContent = allActive ? "Clear all" : "Select all";
    button.setAttribute("aria-label", allActive ? "Clear all Pokémon types" : "Select all Pokémon types");
}
function getCheckedFilterValues(id) {
    const root = document.getElementById(id);
    const choices = [...root.querySelectorAll(".filter-chip")];
    const active = choices.filter(button => button.getAttribute("aria-pressed") === "true").map(button => button.dataset.value);
    if (active.length === choices.length) return [];
    return active.length ? active : ["__none__"];
}
function populateCheckboxFilters(){
    populateStagePyramid();
    populateCheckboxGroup("legendary-filter",[{value:"standard",label:"Non-legendary / non-mythical"},{value:"legendary",label:"Legendary"},{value:"mythical",label:"Mythical"}]);
    const forms=[...new Set(pokemonData.map(p=>String(p.regional_form||"").trim()).filter(Boolean))];
    populateCheckboxGroup("regional-form-filter",[{value:"none",label:"No regional variant"},...forms.map(form=>({value:form.toLowerCase(),label:form}))]);
}
function populateParadoxFilter() {
    const ancient = new Set([
        "great-tusk", "scream-tail", "brute-bonnet", "flutter-mane", "slither-wing",
        "sandy-shocks", "roaring-moon", "walking-wake", "gouging-fire", "raging-bolt"
    ]);
    const future = new Set([
        "iron-treads", "iron-bundle", "iron-hands", "iron-jugulis", "iron-moth",
        "iron-thorns", "iron-valiant", "iron-leaves", "iron-boulder", "iron-crown"
    ]);
    window.paradoxPokemonIds = { ancient, future };
    populateCheckboxGroup("paradox-filter", [
        { value: "non-paradox", label: "Non-paradox" },
        { value: "ancient", label: "Ancient Paradox" },
        { value: "future", label: "Future Paradox" }
    ]);
}

function populateUltraBeastFilter() {
    const ultraBeastIds = new Set([
        "nihilego", "buzzwole", "pheromosa", "xurkitree", "celesteela",
        "kartana", "guzzlord", "poipole", "naganadel", "stakataka", "blacephalon"
    ]);
    window.ultraBeastPokemonIds = ultraBeastIds;
    populateCheckboxGroup("ultra-beast-filter", [
        { value: "pokemon", label: "Pokémon" },
        { value: "ultra-beast", label: "Ultra Beast" }
    ]);
}

function populateNumberOfFormsFilter() {
    const formCounts = new Map();
    pokemonData.forEach(pokemon => {
        if (pokemon.is_mega === true || ["kyogre-primal", "groudon-primal"].includes(String(pokemon.pokemon_id || "").toLowerCase()) || String(pokemon.regional_form || "").trim()) return;
        const speciesId = String(pokemon.species_id ?? pokemon.species ?? pokemon.pokemon_id);
        if (!formCounts.has(speciesId)) formCounts.set(speciesId, new Set());
        formCounts.get(speciesId).add(String(pokemon.pokemon_id));
    });
    window.pokemonNonRegionalFormCounts = formCounts;
    populateCheckboxGroup("number-of-forms-filter", [
        { value: "one", label: "1 Form" },
        { value: "multiple", label: "Multiple Forms" }
    ]);
}

function populateEvolutionFormFilters() {
    const root = document.getElementById("evolution-form-filter");
    if (!root) return;
    const options = [
        { value: "non-mega", label: "Standard Form" },
        { value: "mega", label: "Mega" },
        { value: "primal", label: "Primal Reversion" }
    ];
    populateCheckboxGroup("evolution-form-filter", options);
}

function updateStatSubsetSummaries(data) {
    const stats = [["hp",1,255],["attack",1,255],["defense",1,255],["sp_atk",1,255],["sp_def",1,255],["speed",1,255],["mean_stats",1,255]];
    stats.forEach(([key, sliderMin, sliderMax]) => {
        const track = document.querySelector("#stat-" + key + "-min")?.parentElement?.querySelector(".dual-range-track");
        if (!track) return;
        track.querySelectorAll(".stat-reference-marker,.stat-boxplot-whisker,.stat-boxplot-box").forEach(marker=>marker.remove());
        const values=data.map(p=>key==="mean_stats"?["hp","attack","defense","sp_atk","sp_def","speed"].reduce((sum,field)=>sum+Number(p[field]||0),0)/6:Number(p[key])).filter(Number.isFinite);
        if(!values.length)return;
        const sorted=[...values].sort((a,b)=>a-b);
        const quantile=p=>{const position=(sorted.length-1)*p,lo=Math.floor(position),hi=Math.ceil(position);return sorted[lo]+(sorted[hi]-sorted[lo])*(position-lo);};
        const summary=[{label:"Minimum",value:sorted[0],kind:"min"},{label:"First quartile",value:quantile(.25),kind:"q1"},{label:"Median",value:quantile(.5),kind:"median"},{label:"Third quartile",value:quantile(.75),kind:"q3"},{label:"Maximum",value:sorted.at(-1),kind:"max"}];
        const pct=value=>Math.max(0,Math.min(100,(value-sliderMin)/(sliderMax-sliderMin)*100));
        const whisker=document.createElement("span");whisker.className="stat-boxplot-whisker";whisker.style.left=pct(summary[0].value)+"%";whisker.style.width=Math.max(0,pct(summary[4].value)-pct(summary[0].value))+"%";track.appendChild(whisker);
        const box=document.createElement("span");box.className="stat-boxplot-box";box.style.left=pct(summary[1].value)+"%";box.style.width=Math.max(0,pct(summary[3].value)-pct(summary[1].value))+"%";
        box.title="Q1 "+summary[1].value.toFixed(1)+" · Median "+summary[2].value.toFixed(1)+" · Q3 "+summary[3].value.toFixed(1);track.appendChild(box);
        summary.forEach(item=>{const marker=document.createElement("span");marker.className="stat-reference-marker stat-reference-"+item.kind;marker.style.left=pct(item.value)+"%";marker.title=item.label+": "+item.value.toFixed(1);marker.setAttribute("aria-label",marker.title);track.appendChild(marker);});
    });
}

function populateStatsRangeFilters() {
    const root = document.getElementById("stats-range-filters");
    if (!root) return;
    const stats = [
        {key:"hp",label:"HP",min:1,max:255,color:"#448F0C"},
        {key:"attack",label:"Attack",min:1,max:255,color:"#9B8510"},
        {key:"defense",label:"Defense",min:1,max:255,color:"#97410C"},
        {key:"sp_atk",label:"Sp. Atk",min:1,max:255,color:"#0D7F9D"},
        {key:"sp_def",label:"Sp. Def",min:1,max:255,color:"#304591"},
        {key:"speed",label:"Speed",min:1,max:255,color:"#8B1370"},
        {key:"mean_stats",label:"Mean Base Stats",min:1,max:255,color:"#34475E"}
    ];
    root.replaceChildren();
    stats.forEach(stat => {
        const row = document.createElement("div");
        row.className = "stat-range-row";
        const heading = document.createElement("div");
        heading.className = "stat-range-heading";
        const name = document.createElement("span");
        name.textContent = stat.label;
        row.style.setProperty("--stat-color",stat.color);
        heading.append(name);
        row.appendChild(heading);
        const slider = document.createElement("div");
        slider.className = "dual-range-slider";
        const track = document.createElement("div");
        track.className = "dual-range-track";
        const fill = document.createElement("div");
        fill.className = "dual-range-fill";
        const minLabel=document.createElement("output");minLabel.className="stat-handle-label stat-min-label";
        const maxLabel=document.createElement("output");maxLabel.className="stat-handle-label stat-max-label";
        const minInput = document.createElement("input");
        minInput.type = "range";
        minInput.id = "stat-" + stat.key + "-min";
        minInput.className = "dual-range-input dual-range-min";
        minInput.min = String(stat.min); minInput.max = String(stat.max); minInput.step = "1"; minInput.value = String(stat.min);
        minInput.setAttribute("aria-label", stat.label + " minimum");
        const maxInput = document.createElement("input");
        maxInput.type = "range";
        maxInput.id = "stat-" + stat.key + "-max";
        maxInput.className = "dual-range-input dual-range-max";
        maxInput.min = String(stat.min); maxInput.max = String(stat.max); maxInput.step = "1"; maxInput.value = String(stat.max);
        maxInput.setAttribute("aria-label", stat.label + " maximum");
        const sync = changed => {
            if (Number(minInput.value) > Number(maxInput.value)) {
                if (changed === minInput) maxInput.value = minInput.value;
                else minInput.value = maxInput.value;
            }
            const low = Number(minInput.value), high = Number(maxInput.value);
            const span = stat.max - stat.min;
            fill.style.left = (span ? (low - stat.min) / span * 100 : 0) + "%";
            fill.style.width = (span ? (high - low) / span * 100 : 100) + "%";
            minLabel.textContent=low;maxLabel.textContent=high;
            minLabel.style.left=(span?(low-stat.min)/span*100:0)+"%";
            maxLabel.style.left=(span?(high-stat.min)/span*100:100)+"%";
            updateChart();
        };
        minInput.addEventListener("input", () => sync(minInput));
        maxInput.addEventListener("input", () => sync(maxInput));
        track.append(fill,minLabel,maxLabel);
        slider.append(track, minInput, maxInput);
        row.append(slider);
        root.appendChild(row);
        fill.style.left = "0%";
        fill.style.width = "100%";
        minLabel.textContent=stat.min;maxLabel.textContent=stat.max;
        minLabel.style.left="0%";maxLabel.style.left="100%";
    });
}
function populateStagePyramid() {
    const root = document.getElementById("evolution-stage-filter");
    if (!root) return;
    root.replaceChildren();
    const rows = [
        { stages: 1, label: "Single-stage lines", values: [1] },
        { stages: 2, label: "Two-stage lines", values: [1, 2] },
        { stages: 3, label: "Three-stage lines", values: [1, 2, 3] }
    ];
    rows.forEach(rowConfig => {
        const row = document.createElement("div");
        row.className = "stage-pyramid-row";
        const heading = document.createElement("span");
        heading.className = "stage-pyramid-label";
        heading.textContent = rowConfig.label;
        const buttons = document.createElement("div");
        buttons.className = "stage-pyramid-buttons";
        rowConfig.values.forEach(stage => {
            const exists = pokemonData.some(p =>
                Number(p.number_of_stages) === rowConfig.stages && Number(p.stage) === stage
            );
            if (!exists) return;
            const button = document.createElement("button");
            button.type = "button";
            button.className = "filter-chip";
            button.dataset.value = rowConfig.stages + ":" + stage;
            button.textContent = "Stage " + stage;
            button.style.setProperty("--filter-choice-color", CATEGORY_COLORS[(stage - 1) % CATEGORY_COLORS.length]);
            button.style.backgroundColor = CATEGORY_COLORS[(stage - 1) % CATEGORY_COLORS.length];
            button.style.borderColor = CATEGORY_COLORS[(stage - 1) % CATEGORY_COLORS.length];
            button.style.color = "#ffffff";
            button.setAttribute("aria-pressed", "true");
            button.addEventListener("click", () => {
                button.setAttribute("aria-pressed", String(button.getAttribute("aria-pressed") !== "true"));
                syncFilterChipGroup(root);
                updateChart();
            });
            buttons.appendChild(button);
        });
        row.append(heading, buttons);
        root.appendChild(row);
    });
    syncFilterChipGroup(root);
}

function getColorCategory(p,mode,primary,secondary){
    switch(mode){
        case "type":return getDisplayType(p,primary,secondary)||"Unknown";
        case "stage":return p.stage!==null&&p.stage!==undefined&&p.stage!==""&&Number.isFinite(Number(p.stage))?`Stage ${p.stage}`:"Unknown";
        case "legendary":return p.is_legendary===true?"Legendary":p.is_mythical===true?"Mythical":"Standard";
        case "regional":return p.regional_form||"No regional variant";
        case "generation":return p.generation_introduced?`Generation ${p.generation_introduced}`:"Unknown";
        case "type-count":return Number(p.number_of_types)===2?"Dual Type":"Single Type";
        default:return "Unknown";
    }
}
const CATEGORY_COLORS = [
    "#0072B2", "#E69F00", "#009E73", "#CC79A7",
    "#D55E00", "#56B4E9", "#332288", "#F0E442",
    "#AA4499", "#44AA99", "#999933", "#882255"
];

function getCategoryColorMap(mode, primary = "all", secondary = "all") {
    if (mode === "type" || isQuantitativeColorMode(mode)) return null;

    // Build the mapping from the full dataset so a category keeps its
    // color when filters hide other categories.
    const categories = [...new Set(
        pokemonData.map(p => getColorCategory(p, mode, primary, secondary))
    )].sort((a, b) => a.localeCompare(b));

    return new Map(categories.map((category, index) => [
        category,
        CATEGORY_COLORS[index % CATEGORY_COLORS.length]
    ]));
}

function getCategoryColor(category, mode, colorMap = null) {
    if (mode === "type") return palettes.types[category] || "#999999";
    return colorMap?.get(category) || "#777777";
}

const CONTINUOUS_COLOR_SCALE = [
    [0, "#313695"], [0.25, "#4575b4"], [0.5, "#ffffbf"],
    [0.75, "#fdae61"], [1, "#a50026"]
];
function isQuantitativeColorMode(mode) {
    return typeof mode === "string" && mode.startsWith("stat:");
}
function getQuantitativeColorValue(pokemon, mode) {
    if (!isQuantitativeColorMode(mode)) return NaN;
    const label = mode.slice(5);
    const field = STAT_FIELDS[label];
    return field ? Number(pokemon[field]) : NaN;
}
function getQuantitativeColorScale(mode) {
    const values = pokemonData.map(p => getQuantitativeColorValue(p, mode)).filter(Number.isFinite);
    return { min: values.length ? Math.min(...values) : 0, max: values.length ? Math.max(...values) : 1 };
}
function quantitativeColorbar(mode, scale = getQuantitativeColorScale(mode)) {
    return {
        title: statDisplayLabel(mode.slice(5)),
        thickness: 13, len: 0.78, outlinewidth: 0,
        tickfont: { color: "#c5d0de", size: 9 },
        titlefont: { color: "#c5d0de", size: 10 }
    };
}
function populateColorLegend(data, mode, primary, secondary) {
    const root = document.getElementById("pokemon-type-legend");
    const categories = [...new Set(
        data.map(p => getColorCategory(p, mode, primary, secondary))
    )].sort((a, b) => a.localeCompare(b));
    const categoryColors = getCategoryColorMap(mode, primary, secondary);

    const makeGroup = (label, values, interactive = false) => {
        const group = document.createElement("div");
        group.className = "type-legend-group";
        const heading = document.createElement("div");
        heading.className = "type-legend-heading";
        heading.textContent = label;
        const items = document.createElement("div");
        items.className = "type-legend-items";

        values.forEach(value => {
            const item = document.createElement(interactive ? "button" : "span");
            if (interactive) {
                item.type = "button";
                item.className = "pokemon-type-badge type-legend-button";
                const hidden = hiddenPokemonTypes.has(value);
                item.classList.toggle("is-hidden", hidden);
                item.setAttribute("aria-pressed", String(!hidden));
                item.setAttribute("aria-label", `${value}: ${hidden ? "hidden" : "visible"}. Toggle visibility`);
                item.addEventListener("click", () => {
                    hiddenPokemonTypes.has(value)
                        ? hiddenPokemonTypes.delete(value)
                        : hiddenPokemonTypes.add(value);
                    updateChart();
                });
            } else {
                item.className = "pokemon-type-badge color-category-badge";
            }

            item.textContent = interactive ? value.toUpperCase() : value;
            // Type-filter badges always use the canonical Pokémon type palette.
            item.style.backgroundColor = interactive
                ? (palettes.types[value] || "#777777")
                : getCategoryColor(value, mode, categoryColors);
            items.appendChild(item);
        });

        group.append(heading, items);
        return group;
    };

    const typeCategories = [...new Set(
        data.map(p => getDisplayType(p, primary, secondary))
    )].sort((a, b) => a.localeCompare(b));
    const typeGroups = [
        makeGroup("Visible Types", typeCategories.filter(x => !hiddenPokemonTypes.has(x)), true),
        makeGroup("Hidden Types", typeCategories.filter(x => hiddenPokemonTypes.has(x)), true)
    ];

    // The type-visibility legend is optional on pages/layouts that do not render it.
    if (root) root.replaceChildren(...typeGroups);
    const categoryRoot = document.getElementById("color-category-legend");
    if (categoryRoot) {
        if (mode === "type") categoryRoot.replaceChildren();
        else if (isQuantitativeColorMode(mode)) {
            const scale = getQuantitativeColorScale(mode);
            const wrap = document.createElement("div");
            wrap.className = "continuous-color-legend";
            const heading = document.createElement("div");
            heading.className = "type-legend-heading";
            heading.textContent = "Color scale · " + statDisplayLabel(mode.slice(5));
            const gradient = document.createElement("div");
            gradient.className = "continuous-color-gradient";
            gradient.style.background = "linear-gradient(90deg, " + CONTINUOUS_COLOR_SCALE.map(stop => stop[1]).join(",") + ")";
            const bounds = document.createElement("div");
            bounds.className = "continuous-color-bounds";
            bounds.textContent = scale.min + " — " + scale.max;
            wrap.append(heading, gradient, bounds);
            categoryRoot.replaceChildren(wrap);
        } else categoryRoot.replaceChildren(makeGroup("Point Categories", categories));
    }


}

function captureFilterSnapshot() {
    const chipGroups = {};
    ["pokemon-type-filter", "type-count-filter", "evolution-stage-filter", "legendary-filter", "paradox-filter", "ultra-beast-filter", "number-of-forms-filter", "regional-form-filter", "evolution-form-filter"]
        .forEach(id => {
            chipGroups[id] = [...document.querySelectorAll("#" + id + " .filter-chip")]
                .map(button => [button.dataset.value, button.getAttribute("aria-pressed") === "true"]);
        });
    return {
        chipGroups,
        statRanges: Object.fromEntries(["hp", "attack", "defense", "sp_atk", "sp_def", "speed", "mean_stats"].map(stat => [
            stat,
            [document.getElementById("stat-" + stat + "-min")?.value ?? "0",
             document.getElementById("stat-" + stat + "-max")?.value ?? "0"]
        ])),
        search: document.getElementById("search").value,
        hiddenTypes: [...hiddenPokemonTypes].sort(),
        selectedPokemonIds: selectedPokemonIds === null ? null : [...selectedPokemonIds].sort((a, b) => a - b)
    };
}

function updateFilterHistoryButtons() {
    const undo = document.getElementById("undo-filter-button");
    const redo = document.getElementById("redo-filter-button");
    if (undo) undo.disabled = filterUndoStack.length === 0;
    if (redo) redo.disabled = filterRedoStack.length === 0;
}

function trackFilterHistory() {
    const current = captureFilterSnapshot();
    if (applyingFilterHistory || lastFilterSnapshot === null) {
        lastFilterSnapshot = current;
        updateFilterHistoryButtons();
        return;
    }
    if (JSON.stringify(current) !== JSON.stringify(lastFilterSnapshot)) {
        filterUndoStack.push(lastFilterSnapshot);
        if (filterUndoStack.length > FILTER_HISTORY_LIMIT) filterUndoStack.shift();
        filterRedoStack.length = 0;
        lastFilterSnapshot = current;
    }
    updateFilterHistoryButtons();
}

function restoreFilterSnapshot(snapshot) {
    Object.entries(snapshot.chipGroups).forEach(([id, values]) => {
        const root = document.getElementById(id);
        const states = new Map(values);
        root.querySelectorAll(".filter-chip").forEach(button => {
            button.setAttribute("aria-pressed", String(states.get(button.dataset.value) === true));
        });
        syncFilterChipGroup(root);
    });
    syncPokemonTypeToggleButton();
    Object.entries(snapshot.statRanges || {}).forEach(([stat, bounds]) => {
        const minInput = document.getElementById("stat-" + stat + "-min");
        const maxInput = document.getElementById("stat-" + stat + "-max");
        if (!minInput || !maxInput) return;
        minInput.value = bounds[0];
        maxInput.value = bounds[1];
        const fill = minInput.parentElement.querySelector(".dual-range-fill");
        const minLabel=minInput.parentElement.querySelector(".stat-min-label"),maxLabel=minInput.parentElement.querySelector(".stat-max-label");
        if(minLabel){minLabel.textContent=bounds[0];minLabel.style.left=((Number(bounds[0])-Number(minInput.min))/(Number(minInput.max)-Number(minInput.min))*100)+"%";}
        if(maxLabel){maxLabel.textContent=bounds[1];maxLabel.style.left=((Number(bounds[1])-Number(maxInput.min))/(Number(maxInput.max)-Number(maxInput.min))*100)+"%";}
        const minimum = Number(minInput.min) || 0;
        const span = Number(maxInput.max) - minimum;
        fill.style.left = ((Number(minInput.value) - minimum) / span * 100) + "%";
        fill.style.width = ((Number(maxInput.value) - Number(minInput.value)) / span * 100) + "%";
    });
    document.getElementById("search").value = snapshot.search;
    hiddenPokemonTypes.clear();
    snapshot.hiddenTypes.forEach(type => hiddenPokemonTypes.add(type));
    selectedPokemonIds = snapshot.selectedPokemonIds === null
        ? null
        : new Set(snapshot.selectedPokemonIds);
}

function applyFilterHistorySnapshot(snapshot) {
    applyingFilterHistory = true;
    restoreFilterSnapshot(snapshot);
    updateChart();
    applyingFilterHistory = false;
    lastFilterSnapshot = captureFilterSnapshot();
    updateFilterHistoryButtons();
}

function undoFilterChange() {
    if (!filterUndoStack.length) return;
    filterRedoStack.push(captureFilterSnapshot());
    applyFilterHistorySnapshot(filterUndoStack.pop());
}

function redoFilterChange() {
    if (!filterRedoStack.length) return;
    filterUndoStack.push(captureFilterSnapshot());
    applyFilterHistorySnapshot(filterRedoStack.pop());
}

function getFilteredPokemon() {

    const selectedTypes = getSelectedPokemonTypes();
    const selectedTypeCounts = getCheckedFilterValues("type-count-filter");
    const selectedStatRanges = Object.fromEntries(["hp", "attack", "defense", "sp_atk", "sp_def", "speed", "mean_stats"].map(stat => {
        const minInput = document.getElementById("stat-" + stat + "-min");
        const maxInput = document.getElementById("stat-" + stat + "-max");
        // A missing slider should not prevent the dashboard from initializing.
        if (!minInput || !maxInput) return [stat, [1, 255]];
        return [stat, [Number(minInput.value), Number(maxInput.value)]];
    }));

    const search = document.getElementById("search")
        .value.trim().toLowerCase();
    const selectedStages=getCheckedFilterValues("evolution-stage-filter");
    const legendaryModes=getCheckedFilterValues("legendary-filter");
    const regionalForms=getCheckedFilterValues("regional-form-filter");
    const evolutionForms = getCheckedFilterValues("evolution-form-filter");
    const paradoxModes = getCheckedFilterValues("paradox-filter");
    const ultraBeastModes = getCheckedFilterValues("ultra-beast-filter");
    const numberOfFormsModes = getCheckedFilterValues("number-of-forms-filter");

    return pokemonData.filter(pokemon => {

        const types=[pokemon.type_1,pokemon.type_2].filter(Boolean);
        const matchesTypeCount =
            selectedTypeCounts.length === 0 ||
            selectedTypeCounts.includes(String(pokemon.number_of_types));

        const matchesStats = Object.entries(selectedStatRanges).every(([stat, bounds]) => {
            const value = stat === "mean_stats"
                ? ["hp","attack","defense","sp_atk","sp_def","speed"].reduce((sum,key)=>sum+Number(pokemon[key]||0),0)/6
                : Number(pokemon[stat]);
            return Number.isFinite(value) && value >= bounds[0] && value <= bounds[1];
        });

        const matchesSearch = String(pokemon.name || "").toLowerCase().includes(search);
        const stageKey = Number.isFinite(Number(pokemon.number_of_stages)) && Number.isFinite(Number(pokemon.stage))
            ? Number(pokemon.number_of_stages) + ":" + Number(pokemon.stage) : "";
        const matchesStage = selectedStages.length === 0 || selectedStages.includes(stageKey);
        const legendaryCategory=pokemon.is_legendary===true?"legendary":pokemon.is_mythical===true?"mythical":"standard";
        const matchesLegendary=legendaryModes.length===0||legendaryModes.includes(legendaryCategory);
        const form=String(pokemon.regional_form||"").trim().toLowerCase();
        const matchesRegionalForm=regionalForms.length===0||regionalForms.includes(form||"none");
        const isMega = pokemon.is_mega === true;
        const isPrimal = ["kyogre-primal", "groudon-primal"].includes(String(pokemon.pokemon_id || "").toLowerCase());
        const evolutionFormCategory = isMega ? "mega" : isPrimal ? "primal" : "non-mega";
        const matchesEvolutionForm = evolutionForms.length === 0 ||
            evolutionForms.includes(evolutionFormCategory);
        const paradoxId = String(pokemon.pokemon_id || "").toLowerCase();
        const paradoxCategory = window.paradoxPokemonIds?.ancient.has(paradoxId)
            ? "ancient"
            : window.paradoxPokemonIds?.future.has(paradoxId) ? "future" : "non-paradox";
        const matchesParadox = paradoxModes.length === 0 || paradoxModes.includes(paradoxCategory);
        const isUltraBeast = window.ultraBeastPokemonIds?.has(paradoxId) === true;
        const matchesUltraBeast = ultraBeastModes.length === 0 ||
            ultraBeastModes.includes(isUltraBeast ? "ultra-beast" : "pokemon");
        const speciesId = String(pokemon.species_id ?? pokemon.species ?? pokemon.pokemon_id);
        const nonRegionalFormCount = window.pokemonNonRegionalFormCounts?.get(speciesId)?.size || 1;
        const matchesNumberOfForms = numberOfFormsModes.length === 0 ||
            numberOfFormsModes.includes(nonRegionalFormCount > 1 ? "multiple" : "one");
        const matchesType = selectedTypes.length === 0 ||
            selectedTypes.some(type => types.includes(type));

        return matchesType && matchesTypeCount && matchesStats && matchesSearch &&
            matchesStage && matchesLegendary && matchesParadox && matchesUltraBeast &&
            matchesNumberOfForms && matchesRegionalForm && matchesEvolutionForm;
    });
}


// =========================================
// FILTER DATA — ANALYSIS DATA
// =========================================

function getAnalysisPokemon(visualData) {

    const selectedPrimary = getSelectedPokemonTypes()[0] || "all";
    const selectedSecondary = "all";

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
// Mean Stats is derived from the six base stats; PCA itself uses
// only the six individual base stats.

function calculateStandardization(data, useSample = standardizationMethod === "sample") {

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
            ) / Math.max(1, values.length - (useSample ? 1 : 0))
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
    if (mode !== "sample" && mode !== "population") return;
    standardizationMethod = mode;
    document.querySelectorAll(".display-scale-toggle").forEach(group => {
        const raw = group.querySelector("button[id$=\"raw-view-button\"]");
        const sample = group.querySelector("button[id$=\"z-view-button\"]");
        const population = group.querySelector("button[id$=\"raw-view-button-population\"]");
        [[raw, !isStandardizedView], [sample, isStandardizedView && standardizationMethod === "sample"], [population, isStandardizedView && standardizationMethod === "population"]].forEach(([button, active]) => {
            if (button) { button.classList.toggle("active", active); button.setAttribute("aria-pressed", String(active)); }
        });
    });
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
// Mean Stats is the average of the six raw stats. Its standardized
// projection is unchanged by the common 1/6 scaling factor.

function getComponentProjection(
    stat,
    eigenvector,
    statistics
) {

    if (PCA_FEATURES.includes(stat)) {

        return eigenvector[PCA_FEATURES.indexOf(stat)];
    }

    if (stat === "Mean Stats") {

        const totalSD =
            6 * statistics["Mean Stats"].standardDeviation;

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


function createPCAOverlayTraces(
    pca,
    xStat,
    yStat,
    statistics
) {

    if (!pca || !["Mean Stats", ...PCA_FEATURES].includes(xStat) || !["Mean Stats", ...PCA_FEATURES].includes(yStat)) return [];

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

            legend: "legend3",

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
    if (!pca || !["Mean Stats", ...PCA_FEATURES].includes(xStat) || !["Mean Stats", ...PCA_FEATURES].includes(yStat)) return [];

    const projection = stat => {
        if (PCA_FEATURES.includes(stat)) {
            const v = Array(6).fill(0);
            v[PCA_FEATURES.indexOf(stat)] = 1;
            return v;
        }
        if (stat === "Mean Stats") {
            return PCA_FEATURES.map(feature =>
                statistics[feature].standardDeviation /
                (6 * statistics["Mean Stats"].standardDeviation)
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

    // The outer 2D joint-confidence boundary uses the 3σ chi-square radius.
    const variance = pca.eigenpairs.reduce((sum, pair) => {
        return sum + Math.max(0, pair.value) *
            Math.pow(pair.vector[component], 2);
    }, 0);

    const radius = 3.4394 * Math.sqrt(Math.max(0, variance));
    const padding = Math.max(radius * 0.04, 0.05);

    return [mean - radius - padding, mean + radius + padding];
}


function getSixDimensionalProjectionRange(pca, stat, statistics) {
    if (!pca) return null;
    const vector = PCA_FEATURES.includes(stat)
        ? PCA_FEATURES.map(feature => feature === stat ? 1 : 0)
        : stat === "Mean Stats"
            ? PCA_FEATURES.map(feature => statistics[feature].standardDeviation / (6 * statistics["Mean Stats"].standardDeviation))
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
    const ellipseColors = PC_COLORS.slice(0, 3);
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
            legend: "legend5",
            name: `${coverageLabels[index]} Confidence Region`,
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

        const radius = 3.4394 * Math.sqrt(Math.max(0, pair.value));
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
            legend: "legend4",
            name: `PC${index + 1} (scaled to 3σ)`,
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


function renderPokemonTypeLegend(visualData, selectedPrimary, selectedSecondary) {
    const root = document.getElementById("pokemon-type-legend");
    if (!root) return;
    const types = [...new Set(visualData.map(p => getDisplayType(p, selectedPrimary, selectedSecondary)))].sort();
    const makeGroup = (label, groupTypes) => {
        const group = document.createElement("div");
        group.className = "type-legend-group";
        const heading = document.createElement("div");
        heading.className = "type-legend-heading";
        heading.textContent = label;
        const items = document.createElement("div");
        items.className = "type-legend-items";
        groupTypes.forEach(type => {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "pokemon-type-badge type-legend-button";
            button.textContent = type.toUpperCase();
            button.style.backgroundColor = palettes.types[type] || "#777777";
            const hidden = hiddenPokemonTypes.has(type);
            button.classList.toggle("is-hidden", hidden);
            button.setAttribute("aria-pressed", String(!hidden));
            button.setAttribute("aria-label", `${type}: ${hidden ? "hidden" : "visible"}. Toggle visibility`);
            button.addEventListener("click", () => {
                if (hiddenPokemonTypes.has(type)) hiddenPokemonTypes.delete(type);
                else hiddenPokemonTypes.add(type);
                updateChart();
            });
            items.appendChild(button);
        });
        group.append(heading, items);
        return group;
    };
    root.replaceChildren(
        makeGroup("Visible Types", types.filter(t => !hiddenPokemonTypes.has(t))),
        makeGroup("Hidden Types", types.filter(t => hiddenPokemonTypes.has(t)))
    );
}

// =========================================
// POKEMON SCATTER TRACES
// =========================================

function createPokemonTraces(visualData, xStat, yStat, statistics, standardized) {
    const hoverCoordinateFormat = standardized ? ".2f" : ".0f";
    const primary = getSelectedPokemonTypes()[0] || "all";
    const secondary = "all";
    const mode = document.getElementById("color-by").value;
    if (isQuantitativeColorMode(mode)) {
        const scale = getQuantitativeColorScale(mode);
        const points = visualData.map(p => ({
            pokemon: p,
            x: getCoordinateValue(p, xStat, statistics, standardized),
            y: getCoordinateValue(p, yStat, statistics, standardized),
            z: getQuantitativeColorValue(p, mode)
        })).filter(p => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z));
        if (scatterLayerMode === "points") return [{
            meta: {traceRole: "pokemonContinuous"},
            type: "scatter", mode: "markers",
            x: points.map(p => p.x), y: points.map(p => p.y),
            text: points.map(p => p.pokemon.name),
            customdata: points.map(({pokemon:p}) => [
                p.type_1, p.type_2, p.total, p.hp, p.attack, p.defense,
                p.sp_atk, p.sp_def, p.speed,
                p.image_url || `../${p.image_file_path}`,
                p.pokedex_number, pokemonRowIds.get(p)
            ]),
            marker: {
                color: points.map(p => p.z), cmin: scale.min, cmax: scale.max,
                colorscale: CONTINUOUS_COLOR_SCALE, showscale: true,
                colorbar: quantitativeColorbar(mode), size: 9, opacity: 0.82,
                line: {color: "#ffffff55", width: 0.5}
            },
            showlegend: false, hoverinfo: "none"
        }];
        if (!points.length) return [];
        const meanX = points.reduce((sum,p)=>sum+p.x,0)/points.length;
        const meanY = points.reduce((sum,p)=>sum+p.y,0)/points.length;
        const meanZ = points.reduce((sum,p)=>sum+p.z,0)/points.length;
        return [{
            meta: {traceRole: "categoryMean", category: "Overall mean"},
            type: "scatter", mode: "markers", name: "Overall mean",
            x: [meanX], y: [meanY], showlegend: false,
            marker: {size: 17, symbol: "diamond", color: meanZ, cmin: scale.min, cmax: scale.max,
                colorscale: CONTINUOUS_COLOR_SCALE, showscale: true, colorbar: quantitativeColorbar(mode),
                line: {color: "#ffffff", width: 1.5}},
            text: [`Overall mean (n = ${points.length})`],
            hovertemplate: `%{text}<br>%{x:${hoverCoordinateFormat}}, %{y:${hoverCoordinateFormat}}<extra></extra>`
        }];
    }
    const categoryColors = getCategoryColorMap(mode, primary, secondary);
    const groups = new Map();

    visualData.forEach(pokemon => {
        const category = getColorCategory(pokemon, mode, primary, secondary);
        if (!groups.has(category)) groups.set(category, []);
        groups.get(category).push(pokemon);
    });

    const traces = [];
    for (const [category, members] of groups) {
        const color = getCategoryColor(category, mode, categoryColors);
        const x = members.map(p => getCoordinateValue(p, xStat, statistics, standardized));
        const y = members.map(p => getCoordinateValue(p, yStat, statistics, standardized));
        const points = x.map((value, index) => ({x: value, y: y[index]}))
            .filter(point => Number.isFinite(point.x) && Number.isFinite(point.y));

        if (scatterLayerMode === "points") {
            traces.push({
                meta: {traceRole: "pokemonCategory", category},
                x, y,
                text: members.map(p => p.name),
                customdata: members.map(p => [
                    p.type_1, p.type_2, p.total, p.hp, p.attack, p.defense,
                    p.sp_atk, p.sp_def, p.speed,
                    p.image_url || `../${p.image_file_path}`,
                    p.pokedex_number, pokemonRowIds.get(p)
                ]),
                mode: "markers",
                type: "scatter",
                name: category,
                showlegend: false,
                marker: {color, size: 9, opacity: 0.8, line: {color: "#ffffff55", width: 0.5}},
                hoverinfo: "none"
            });
        }

        if (scatterLayerMode === "centroids" && points.length) {
            const meanX = points.reduce((sum, point) => sum + point.x, 0) / points.length;
            const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length;
            const covXX = points.reduce((sum, point) => sum + (point.x - meanX) ** 2, 0) / points.length;
            const covYY = points.reduce((sum, point) => sum + (point.y - meanY) ** 2, 0) / points.length;
            const covXY = points.reduce((sum, point) => sum + (point.x - meanX) * (point.y - meanY), 0) / points.length;
            const angle = 0.5 * Math.atan2(2 * covXY, covXX - covYY);
            const root = Math.sqrt(Math.max(0, ((covXX - covYY) / 2) ** 2 + covXY ** 2));
            const major = Math.sqrt(Math.max(0, (covXX + covYY) / 2 + root));
            const minor = Math.sqrt(Math.max(0, (covXX + covYY) / 2 - root));
            const ellipseX = [], ellipseY = [];
            for (let step = 0; step <= 64; step++) {
                const t = step / 64 * Math.PI * 2;
                const u = major * Math.cos(t), v = minor * Math.sin(t);
                ellipseX.push(meanX + u * Math.cos(angle) - v * Math.sin(angle));
                ellipseY.push(meanY + u * Math.sin(angle) + v * Math.cos(angle));
            }
            const hex = color.match(/^#([0-9a-f]{6})$/i)?.[1];
            const fillColor = hex
                ? "rgba(" + [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16)).join(",") + ",0.13)"
                : "rgba(150,170,190,0.13)";
            traces.push({
                meta: {traceRole: "categorySpread", category},
                x: ellipseX, y: ellipseY,
                mode: "lines", type: "scatter", showlegend: false,
                line: {color, width: 1.5, dash: "dot"},
                fill: "toself", fillcolor: fillColor, hoverinfo: "skip"
            });
            traces.push({
                meta: {traceRole: "categoryMean", category},
                x: [meanX],
                y: [meanY],
                mode: "markers",
                type: "scatter",
                name: `${category} mean`,
                showlegend: false,
                marker: {color, size: 17, symbol: "diamond", line: {color: "#ffffff", width: 1.5}},
                text: [`${category} mean (n = ${points.length})`],
                hovertemplate: `%{text}<br>%{x:${hoverCoordinateFormat}}, %{y:${hoverCoordinateFormat}}<extra></extra>`
            });
        }
    }

    return traces;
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
            ? `${stat}: [%{customdata[0]:.2f}, %{customdata[1]:.2f}]<br>Pokémon: %{customdata[2]}<extra></extra>`
            : `${stat}: [%{customdata[0]:.0f}, %{customdata[1]:.0f}]<br>Pokémon: %{customdata[2]}<extra></extra>`
    } : {
        type: "bar",
        x: scaledCounts,
        y: centers,
        width: binSize * 0.96,
        customdata: binDetails,
        orientation: "h",
        hovertemplate: standardized
            ? `${stat}: [%{customdata[0]:.2f}, %{customdata[1]:.2f}]<br>Pokémon: %{customdata[2]}<extra></extra>`
            : `${stat}: [%{customdata[0]:.0f}, %{customdata[1]:.0f}]<br>Pokémon: %{customdata[2]}<extra></extra>`
    };
    trace.marker = { color, line: { color: "#152338", width: 1 } };
    trace.opacity = 0.88;

    const sharedMargins = { l: 5, r: 5, t: 12, b: 155 };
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

    return {
        autosize: true,
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: {
            color: "#c5d0de",
            family: "Manrope, sans-serif"
        },

        // Compact legend rows leave more room for the actual scatter axes.
        margin: { l: 55, r: 18, t: 12, b: 155, autoexpand: false },

        xaxis: {
            title: { text: "" },
            range: xRange,
            gridcolor: "#29394f",
            zerolinecolor: "#29394f"
        },

        yaxis: {
            title: {
                text: standardized ? `${statDisplayLabel(yStat)} (z-score)` : statDisplayLabel(yStat),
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
            title: { text: "2×2 Subsystem · Means & Linear Fit" },
            orientation: "h", x: 0, y: -0.04,
            bgcolor: "rgba(0,0,0,0)", font: { color: "#c5d0de", size: 10 }
        },
        legend2: {
            title: { text: "2×2 PCA Components · Scaled to 3σ" },
            orientation: "h", x: 0, y: -0.14,
            bgcolor: "rgba(0,0,0,0)", font: { color: "#c5d0de", size: 10 }
        },
        legend3: {
            title: { text: "6×6 PCA Projections" },
            orientation: "h", x: 0, y: -0.24,
            bgcolor: "rgba(0,0,0,0)", font: { color: "#c5d0de", size: 10 }
        },
        legend4: {
            title: { text: "6×6 Confidence Regions" },
            orientation: "h", x: 0, y: -0.34,
            bgcolor: "rgba(0,0,0,0)", font: { color: "#c5d0de", size: 10 }
        },
        legend5: {
            title: { text: "2×2 Confidence Regions" },
            orientation: "h", x: 0, y: -0.44,
            bgcolor: "rgba(0,0,0,0)", font: { color: "#c5d0de", size: 10 }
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

    let ellipseX = getThreeSigmaEllipseRange(pca2, "x");
    let ellipseY = getThreeSigmaEllipseRange(pca2, "y");
    if (!standardized && ellipseX && ellipseY) {
        const sx = statistics[xStat], sy = statistics[yStat];
        ellipseX = ellipseX.map(value => sx.mean + value * sx.standardDeviation);
        ellipseY = ellipseY.map(value => sy.mean + value * sy.standardDeviation);
    }
    const projectedX = getSixDimensionalProjectionRange(pca6, xStat, statistics);
    const projectedY = getSixDimensionalProjectionRange(pca6, yStat, statistics);
    const expandedX = expandRangeToInclude(expandRangeToInclude(xRange, ellipseX), projectedX);
    const expandedY = expandRangeToInclude(expandRangeToInclude(yRange, ellipseY), projectedY);
    xRange.splice(0, 2, ...expandedX);
    yRange.splice(0, 2, ...expandedY);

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
        analysisData, xStat, yStat, statistics, standardized
    );

    const meanX = pca2?.meanX ?? 0;
    const meanY = pca2?.meanY ?? 0;
    const meanXValue = standardized ? meanX : statistics[xStat].mean + meanX * statistics[xStat].standardDeviation;
    const meanYValue = standardized ? meanY : statistics[yStat].mean + meanY * statistics[yStat].standardDeviation;
    traces.push({
        meta: { visualFeature: "meanX" },
        x: [meanXValue, meanXValue], y: yRange,
        mode: "lines", type: "scatter", legend: "legend",
        name: "Mean X", line: { color: "#F87171", width: 1.8, dash: "dash" },
        hoverinfo: "skip"
    });
    traces.push({
        meta: { visualFeature: "meanY" },
        x: xRange, y: [meanYValue, meanYValue],
        mode: "lines", type: "scatter", legend: "legend",
        name: "Mean Y", line: { color: "#FB923C", width: 1.8, dash: "dash" },
        hoverinfo: "skip"
    });

    const regression = calculateLinearRegression(
        analysisData, xStat, yStat, statistics, standardized
    );

    if (regression) {
        const correlationLabel = regression.r === null
            ? "r = undefined"
            : `r = ${regression.r.toFixed(3)}`;

        traces.push({
            legend: "legend",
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
    const pearsonR = regression?.r;
    layout.annotations = [{
        text: "r = " + (Number.isFinite(pearsonR) ? pearsonR.toFixed(3) : "—"),
        xref: "paper", yref: "paper", x: 0.97, y: 0.97,
        xanchor: "right", yanchor: "top", showarrow: false,
        bgcolor: "rgba(8,18,31,.82)", bordercolor: "#34475e",
        borderwidth: 1, borderpad: 4,
        font: { size: 10, color: "#f1f5fb" }
    }];

    const chartElement = document.getElementById(chartId);
    if (!chartElement) return Promise.resolve();
    const chartContainer = chartElement.closest(".scatter-container");
    if (chartContainer) {
        chartContainer.style.display = "block";
        chartContainer.style.width = "100%";
        chartContainer.style.height = "560px";
        chartContainer.style.minHeight = "560px";
    }
    chartElement.style.display = "block";
    chartElement.style.position = "relative";
    chartElement.style.width = "100%";
    chartElement.style.height = "560px";
    chartElement.style.minHeight = "560px";
    const measuredWidth = chartElement.getBoundingClientRect().width ||
        chartContainer?.getBoundingClientRect().width ||
        chartElement.parentElement?.getBoundingClientRect().width || 800;
    return Plotly.react(chartElement, traces, {
        ...layout,
        autosize: false,
        width: Math.max(320, Math.floor(measuredWidth)),
        height: 560
    }, {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToAdd: ["select2d", "lasso2d"]
    }).then(() => new Promise(resolve => requestAnimationFrame(() => {
        if (window.Plotly?.Plots) Plotly.Plots.resize(chartElement);
        resolve();
    })));
}

function updateNoResultsOverlay(isEmpty) {
    document.querySelectorAll(".no-results-overlay").forEach(overlay => overlay.remove());
    document.querySelectorAll(".no-results-host").forEach(host => host.classList.remove("no-results-host"));
    if (!isEmpty) return;
    const section = document.getElementById(activeExplorerPage);
    if (!section) return;
    let host = null;
    if (activeExplorerPage === "single-variable-explorer") {
        host = section.querySelector(".single-variable-charts");
    } else if (activeExplorerPage === "single-categorical-explorer") {
        host = section.querySelector(".categorical-chart-panel");
    } else if (activeExplorerPage === "quantitative-explorer") {
        const mode = document.getElementById("quantitative-plot-type")?.value || "marginal";
        host = mode === "marginal" || mode === "scatter"
            ? section.querySelector(".marginal-chart")
            : section.querySelector(".quantitative-chart-panel");
    } else {
        host = section.querySelector("#facet-grid-panels") ||
            section.querySelector(".categorical-chart-panel") ||
            section.querySelector(".categorical-workspace") ||
            section.querySelector(".facetgrid-chart") ||
            section.querySelector(".pairplot-chart");
    }
    if (!host) return;
    host.classList.add("no-results-host");
    const overlay = document.createElement("div");
    overlay.className = "no-results-overlay";
    overlay.setAttribute("role", "status");
    const image = document.createElement("img");
    image.src = "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/other/official-artwork/25.png";
    image.alt = "Pikachu";
    const message = document.createElement("div");
    message.className = "no-results-message";
    const heading = document.createElement("strong");
    heading.textContent = "No Pokémon match these filters";
    const detail = document.createElement("span");
    detail.textContent = "Try adjusting or clearing one or more filters.";
    message.append(heading, detail);
    overlay.append(image, message);
    host.appendChild(overlay);
}

// =========================================
// UPDATE DASHBOARD
// =========================================

function updateChart() {
    trackFilterHistory();
    const generation = ++renderGeneration;
    suppressSelectionEvents = true;
    if (activeExplorerPage === "pokemon-profile-explorer") {
        updateCategoricalExplorer(pokemonData, activeExplorerPage);
        suppressSelectionEvents = false;
        return;
    }

    const visualData = getFilteredPokemon();
    const analysisData = getAnalysisPokemon(visualData);
    updateStatSubsetSummaries(analysisData);
    const globalCount = document.getElementById("global-selected-count");
    if (globalCount) globalCount.textContent = `${analysisData.length.toLocaleString()} / ${pokemonData.length.toLocaleString()}`;
    const fractionLabel = document.getElementById("population-fraction");
    if (fractionLabel) {
        fractionLabel.textContent = `${analysisData.length.toLocaleString()} / ${pokemonData.length.toLocaleString()} Pokémon`;
        fractionLabel.title = "Pokémon in the active analysis subset / total Pokémon in the dataset";
    }
    updateNoResultsOverlay(analysisData.length === 0);
    if (analysisData.length === 0 && activeExplorerPage !== "single-pokemon-explorer") {
        suppressSelectionEvents = false;
        return;
    }

    const xStat = document.getElementById("x-axis").value;
    const yStat = document.getElementById("y-axis").value;
    const standardized = isStandardizedView;

    // Use one reference population consistently for z-scores, mean lines,
    // regression coordinates, and both PCA systems.
    standardizationReference = calculateStandardization(analysisData.length ? analysisData : pokemonData, standardizationMethod === "sample");
    standardizationReferenceInfo = { label: "Current filtered subset", count: analysisData.length };

    if (activeExplorerPage !== "quantitative-explorer") {
        if (typeof updateCategoricalExplorer === "function") {
            updateCategoricalExplorer(analysisData, activeExplorerPage);
        }
        suppressSelectionEvents = false;
        return;
    }

    const statistics = standardizationReference;
    const analysisMeans = statistics;
    const pca6 = calculateGlobalPCA(analysisData, statistics);
    const pca2 = calculateTwoDimensionalPCA(analysisData, xStat, yStat, statistics);

    const status = document.getElementById("standardization-status");
    if (status) status.textContent = standardizationMethod === "sample" ? "Sample standard deviation" : "Population standard deviation";

    const selectedPrimary = getSelectedPokemonTypes()[0] || "all";
    const selectedSecondary = "all";
    const colorMode=document.getElementById("color-by").value;
    populateColorLegend(visualData,colorMode,selectedPrimary,selectedSecondary);

    const quantitativeMode = document.getElementById("quantitative-plot-type").value;
    const marginalView = document.getElementById("quantitative-marginal-view");
    const alternateView = document.getElementById("quantitative-chart-panel");
    const scatterOnly = quantitativeMode === "scatter";
    const useScatter = quantitativeMode === "marginal" || scatterOnly;
    marginalView.style.display = useScatter ? "grid" : "none";
    marginalView.classList.toggle("scatter-only", scatterOnly);
    alternateView.style.display = useScatter ? "none" : "block";
    if (!useScatter) {
        requestAnimationFrame(() => requestAnimationFrame(() => {
            if (generation !== renderGeneration || activeExplorerPage !== "quantitative-explorer") return;
            const chart = document.getElementById("quantitative-chart");
            alternateView.style.display = "block";
            chart.style.display = quantitativeMode === "residuals" ? "none" : "block";
            chart.style.width = "100%";
            chart.style.height = "550px";
            Promise.resolve(renderQuantitativeExplorer(analysisData)).then(() => {
                if (generation !== renderGeneration) return;
                ["quantitative-chart","residual-original-chart","residual-vs-x-chart"].forEach(id => {
                    const element=document.getElementById(id);
                    if(element&&element._fullLayout) Plotly.Plots.resize(element);
                });
                suppressSelectionEvents=false;
            }).catch(error => {
                console.error("Quantitative visualization failed:",error);
                if(generation===renderGeneration)suppressSelectionEvents=false;
            });
        }));
        return;
    }

    document.getElementById("x-axis-label").textContent = standardized
        ? `${xStat} (z-score)`
        : xStat;

    // The scatter and both marginal histograms receive the exact same ranges.
    // This is especially important when the 3σ ellipse expands the Y range.
    const ranges = getDisplayAxisRanges(
        visualData, xStat, yStat, statistics, standardized, pca2, pca6
    );

    // Wait until the explorer is visible before creating any Plotly surface.
    // Rendering even the marginal histograms while their parent is hidden can
    // leave Plotly with a zero-sized SVG that a later resize does not repair.
    const scatterPromise = new Promise((resolve, reject) => {
        requestAnimationFrame(() => requestAnimationFrame(() => {
            if (generation !== renderGeneration || activeExplorerPage !== "quantitative-explorer") {
                resolve();
                return;
            }
            const scatter=document.getElementById("raw-scatter");
            const container=scatter?.closest(".scatter-container");
            if(container) {
                container.style.display="block";
                container.style.width="100%";
                container.style.height="560px";
            }
            if(scatter) {
                scatter.style.display="block";
                scatter.style.width="100%";
                scatter.style.height="560px";
            }
            const histogramPromises = quantitativeMode === "marginal" ? [
                drawMarginalHistogram("raw-x-histogram", analysisData, xStat, statistics, standardized, "v", ranges.xRange),
                drawMarginalHistogram("raw-y-histogram", analysisData, yStat, statistics, standardized, "h", ranges.yRange)
            ] : [];
            Promise.all([
                ...histogramPromises,
                drawScatter(
                    "raw-scatter", visualData, analysisData, statistics,
                    standardized, pca6, pca2, analysisMeans, ranges
                )
            ]).then(resolve, reject);
        }));
    });

    Promise.all([scatterPromise])
        .then(() => {
            if (generation !== renderGeneration) return;
            if (window.Plotly?.Plots) {
                Plotly.Plots.resize(document.getElementById("raw-scatter"));
                if (quantitativeMode === "marginal") {
                    Plotly.Plots.resize(document.getElementById("raw-x-histogram"));
                    Plotly.Plots.resize(document.getElementById("raw-y-histogram"));
                }
            }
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
            .filter(point => chart.data[point.curveNumber]?.meta?.traceRole === "pokemonCategory")
            .map(point => {
                const custom = chart.data[point.curveNumber]?.customdata?.[point.pointNumber];
                return Array.isArray(custom) ? custom[11] : null;
            })
            .filter(Number.isInteger);

        // Category-mean diamonds are visual summaries, not selectable Pokémon.
        if (!selectedIds.length) return;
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
    initializePokemonHoverForChart("raw-scatter");
}

function initializePokemonHoverForChart(chartId) {
    const chart = document.getElementById(chartId);
    if (!chart || !chart.on || chart._pokemonHoverInitialized) return;
    chart._pokemonHoverInitialized = true;
    const container = chart.parentElement;
    container.style.position = "relative";
    let card = container.querySelector(".pokemon-hover-card");
    if (!card) {
        card = document.createElement("div");
        card.className = "pokemon-hover-card";
        container.appendChild(card);
    }
    chart.on("plotly_hover", event => {
        const point = event?.points?.[0];
        const custom = point?.customdata;
        if (!Array.isArray(custom) || custom.length < 12) return;
        // Every individual-point trace stores the standard Pokémon metadata
        // tuple at the end of customdata; chart-specific coordinates precede it.
        const pokemon = custom.slice(-12);
        const [type1, type2] = pokemon;
        const imageUrl = pokemon[9];
        const dexNumber = pokemon[10];
        card.replaceChildren();
        const image = document.createElement("img");
        image.src = imageUrl || "";
        image.alt = point.text || "Pokémon";
        const info = document.createElement("div");
        info.className = "hover-pokemon-info";
        const heading = document.createElement("h3");
        heading.textContent = String(point.text || "Pokémon").split(" · ")[0];
        const number = document.createElement("p");
        number.textContent = "Pokédex #" + (dexNumber ?? "—");
        const typeRow = document.createElement("p");
        typeRow.className = "hover-pokemon-types";
        [type1, type2].filter(Boolean).forEach(type => {
            const badge = document.createElement("span");
            badge.className = "pokemon-type-badge";
            badge.textContent = String(type).toUpperCase();
            badge.style.backgroundColor = palettes?.types?.[type] || "#777777";
            typeRow.appendChild(badge);
        });
        const coordinate = document.createElement("p");
        const statDigits = isStandardizedView ? 2 : 0;
        if (chartId === "single-dotplot-chart") {
            const stat = document.getElementById("single-variable-stat")?.value || "Stat";
            coordinate.textContent = stat + (isStandardizedView ? " (z-score)" : "") + ": " + Number(custom[0]).toFixed(statDigits);
        } else if (chartId === "pairplot-chart" || chartId.startsWith("facet-chart-")) {
            coordinate.textContent = custom[0] + ": " + Number(custom[2]).toFixed(statDigits) + "\n" + custom[1] + ": " + Number(custom[3]).toFixed(statDigits);
            coordinate.style.whiteSpace = "pre-line";
        } else if (chartId === "mixed-chart") {
            coordinate.textContent = (document.getElementById("mixed-y")?.value.replace("stat:", "") || "Stat") + (isStandardizedView ? " (z-score)" : "") + ": " + Number(custom[0]).toFixed(statDigits);
        } else {
            const xLabel = document.getElementById("x-axis")?.value || "X";
            const yLabel = chartId === "residual-vs-x-chart" ? "Residual" : (document.getElementById("y-axis")?.value || "Y");
            const displayX = Number(point.x).toFixed(chartId === "residual-vs-x-chart" ? 0 : statDigits);
            const displayY = Number(point.y).toFixed(chartId === "residual-vs-x-chart" ? 2 : statDigits);
            coordinate.textContent = xLabel + ": " + displayX + "\n" + yLabel + ": " + displayY;
            coordinate.style.whiteSpace = "pre-line";
        }
        const isTwoQuantitativeHover = chartId === "raw-scatter" || chartId === "residual-vs-x-chart";
        info.append(heading, number, typeRow, coordinate);
        card.append(image, info);
        card.style.display = "block";
        if (chartId === "mixed-chart" && event.event &&
            Number.isFinite(event.event.clientX) && Number.isFinite(event.event.clientY)) {
            const pointer = event.event;
            const containerRect = container.getBoundingClientRect();
            const width = card.offsetWidth || 220, height = card.offsetHeight || 220;
            card.style.left = Math.max(5, Math.min(pointer.clientX - containerRect.left + 14, container.clientWidth - width - 5)) + "px";
            card.style.top = Math.max(5, Math.min(pointer.clientY - containerRect.top + 14, container.clientHeight - height - 5)) + "px";
            return;
        }
        const xAxis = point.xaxis || chart._fullLayout?.xaxis, yAxis = point.yaxis || chart._fullLayout?.yaxis;
        if (!xAxis || !yAxis) return;
        const subplotAxes = Boolean(point.xaxis && point.yaxis && (chartId === "pairplot-chart" || chartId.startsWith("facet-chart-")));
        const px = xAxis.l2p(point.x) + (subplotAxes ? (xAxis._offset || 0) : chart._fullLayout.margin.l);
        const py = yAxis.l2p(point.y) + (subplotAxes ? (yAxis._offset || 0) : chart._fullLayout.margin.t);
        const chartRect = chart.getBoundingClientRect();
        const containerRect = container.getBoundingClientRect();
        const leftOffset = chartRect.left - containerRect.left;
        const topOffset = chartRect.top - containerRect.top;
        const width = card.offsetWidth || 220, height = card.offsetHeight || 220;
        let left = leftOffset + px + 14;
        let top = topOffset + py - height / 2;
        if (left + width > container.clientWidth) left = leftOffset + px - width - 14;
        top = Math.max(5, Math.min(top, container.clientHeight - height - 5));
        card.style.left = left + "px";
        card.style.top = top + "px";
    });
    chart.on("plotly_unhover", () => { card.style.display = "none"; });
}


// =========================================
// RESET FILTERS
// =========================================

function resetFilters() {

    ["pokemon-type-filter","type-count-filter","evolution-stage-filter","evolution-form-filter","legendary-filter","paradox-filter","ultra-beast-filter","number-of-forms-filter","regional-form-filter"].forEach(id=>{
        const root=document.getElementById(id);
        root.querySelectorAll(".filter-chip").forEach(button => button.setAttribute("aria-pressed", "true"));
        syncFilterChipGroup(root);
    });
    syncPokemonTypeToggleButton();
    document.getElementById("color-by").value="type";
    scatterLayerMode = "points";
    [["points", "points-layer-button"], ["centroids", "centroids-layer-button"]]
        .forEach(([mode, id]) => {
            const button = document.getElementById(id);
            const active = mode === "points";
            button.classList.toggle("active", active);
            button.setAttribute("aria-pressed", String(active));
        });

    ["hp", "attack", "defense", "sp_atk", "sp_def", "speed", "mean_stats"].forEach(stat => {
        const minInput = document.getElementById("stat-" + stat + "-min");
        const maxInput = document.getElementById("stat-" + stat + "-max");
        if (!minInput || !maxInput) return;
        minInput.value = minInput.min;
        maxInput.value = maxInput.max;
        const fill = minInput.parentElement.querySelector(".dual-range-fill");
        const minLabel=minInput.parentElement.querySelector(".stat-min-label"),maxLabel=minInput.parentElement.querySelector(".stat-max-label");
        if(minLabel){minLabel.textContent=minInput.value;minLabel.style.left="0%";}
        if(maxLabel){maxLabel.textContent=maxInput.value;maxLabel.style.left="100%";}
        const minimum = Number(minInput.min) || 0;
        const span = (Number(maxInput.max) || 1) - minimum;
        fill.style.left = ((Number(minInput.value) - minimum) / span * 100) + "%";
        fill.style.width = ((Number(maxInput.value) - Number(minInput.value)) / span * 100) + "%";
    });

    document.getElementById("search").value = "";

    document.getElementById("x-axis").value = "Attack";
    document.getElementById("y-axis").value = "Defense";
    isStandardizedView = false;
    standardizationMethod = "sample";
    document.getElementById("raw-view-button").classList.add("active");
    document.getElementById("raw-view-button").setAttribute("aria-pressed", "true");
    document.getElementById("standard-view-button").classList.remove("active");
    document.getElementById("standard-view-button").setAttribute("aria-pressed", "false");
    document.getElementById("view-description").textContent = "Original Pokémon base-stat values";

    hiddenPokemonTypes.clear();
    selectedPokemonIds = null;

    // Reset the statistical reference population to the complete Pokédex.
    referencePopulationMode = "subset";
    standardizationMethod = "sample";
    standardizationReference = calculateStandardization(pokemonData, true);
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
