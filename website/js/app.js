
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
let scatterLayerMode = "pokemon";
let standardizationMethod = "subset";
let activeExplorerPage = "single-pokemon-explorer";
let pokemonTypeMatchMode = "OR";

const EXPLORER_PAGE_IDS = new Set([
    "pokemon-profile-explorer",
    "single-pokemon-explorer",
    "single-variable-explorer",
    "single-categorical-explorer",
    "quantitative-explorer",
    "categorical-explorer",
    "mixed-explorer",
    "three-variables-explorer",
    "pairplot",
    "pca-explorer"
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
            : "single-pokemon-explorer";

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

const STAT_FIELDS = { ...BASE_STAT_FIELDS, ...CALCULATED_STAT_FIELDS, ...PCA_6X6_STAT_FIELDS };

// PCA score fields are quantitative axes, but are derived after the base-stat PCA is fit.
const STAT_COLUMNS = [...Object.keys(BASE_STAT_FIELDS), ...Object.keys(CALCULATED_STAT_FIELDS)];
const STAT_DISPLAY_LABELS = {};
function statDisplayLabel(stat) { return STAT_DISPLAY_LABELS[stat] || stat; }

// Total Stats is derived from the six base stats.
// PCA itself uses only these six features.
const PCA_FEATURES = Object.keys(BASE_STAT_FIELDS).filter(stat => stat !== "Total Stats");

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

    const types = window.sortPokemonTypes(Object.keys(palettes.types)
        .filter(type => type[0] === type[0].toUpperCase()));

    populateCheckboxGroup("pokemon-type-filter", types.map(type => ({ value: type, label: type })));
    document.getElementById("clear-pokemon-types").addEventListener("click", () => {
        const buttons = [...document.querySelectorAll("#pokemon-type-filter .filter-chip")];
        const allActive = buttons.every(button => button.getAttribute("aria-pressed") === "true");
        buttons.forEach(button => button.setAttribute("aria-pressed", String(!allActive)));
        syncPokemonTypeToggleButton();
        updateChart();
    });
    syncPokemonTypeToggleButton();
    document.getElementById("pokemon-type-match-mode")?.addEventListener("click", () => {
        pokemonTypeMatchMode = pokemonTypeMatchMode === "OR" ? "AND" : "OR";
        updateTypeMatchModeButton();
        updateChart();
    });
    populateCheckboxFilters();
    populateCheckboxGroup("type-count-filter", [{ value: "1", label: "Single Type" }, { value: "2", label: "Dual Type" }]);
    populateEvolutionFormFilters();
    populateParadoxFilter();
    populateUltraBeastFilter();
    populateNumberOfFormsFilter();
    populateStatsRangeFilters();
    populateBiologyRangeFilters();
    ["pokemon-type-filter", "type-count-filter", "evolution-stage-filter", "legendary-filter", "baby-filter", "paradox-filter", "ultra-beast-filter", "number-of-forms-filter", "regional-form-filter", "region-filter", "generation-filter", "species-generation-filter", "primal-filter", "evolution-form-filter"].forEach(id => {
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

    document.querySelectorAll("[data-display-scale-select]").forEach(select => {
        select.addEventListener("change", () => setDisplayMode(select.value));
    });

    ["pca-visualization", "pca-projection-x", "pca-projection-y", "pca-comparison-mode"].forEach(id => {
        document.getElementById(id)?.addEventListener("change", () => {
            if (activeExplorerPage === "pca-explorer") updateChart();
        });
    });

    ["pokemon", "centroids", "ellipses"].forEach(mode => {
        document.getElementById(mode + "-layer-button")?.addEventListener("click", () => {
            setScatterLayerMode(mode);
        });
    });
    document.getElementById("quantitative-plot-type")?.addEventListener("change", syncScatterLayerControls);
    syncScatterLayerControls();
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


function setDisplayMode(mode = "raw") {
    const nextMode = ["subset", "full"].includes(mode) ? mode : "raw";
    const nextStandardized = nextMode !== "raw";
    isStandardizedView = nextStandardized;
    standardizationMethod = nextMode === "full" ? "full" : "subset";

    document.querySelectorAll("[data-display-scale-select]").forEach(select => {
        select.value = nextMode;
    });

    const description = document.getElementById("view-description");
    if (description) {
        description.textContent = nextMode === "raw"
            ? "Original Pokémon base-stat values"
            : nextMode === "subset"
                ? "Z-scores relative to the currently selected Pokémon subset"
                : "Z-scores relative to the full Pokédex";
    }
    updateChart();
}

function syncScatterLayerControls() {
    const controls = document.getElementById("scatter-layer-control");
    const isMarginal = document.getElementById("quantitative-plot-type")?.value === "marginal";
    if (controls) controls.hidden = !isMarginal;
}
function setScatterLayerMode(mode) {
    if (!["pokemon", "centroids", "ellipses"].includes(mode)) return;
    scatterLayerMode = mode;
    ["pokemon", "centroids", "ellipses"].forEach(key => {
        const button = document.getElementById(key + "-layer-button");
        if (!button) return;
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
    root.classList.toggle("generation-chip-grid",["generation-filter","species-generation-filter"].includes(containerId));
    root.classList.toggle("region-chip-grid",containerId==="region-filter");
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
            button.style.setProperty("--pokemon-type-color", color);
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
    updateTypeMatchModeButton();
}
function updateTypeMatchModeButton() {
    const button = document.getElementById("pokemon-type-match-mode");
    if (!button) return;
    button.textContent = pokemonTypeMatchMode;
    button.setAttribute("aria-label", pokemonTypeMatchMode === "OR"
        ? "Type filter mode OR: match at least one selected type"
        : "Type filter mode AND: match every selected type");
    button.setAttribute("aria-pressed", String(pokemonTypeMatchMode === "AND"));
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
    populateCheckboxGroup("legendary-filter",[
        {value:"standard",label:"Non-legendary / non-mythical"},
        {value:"pseudo",label:"Pseudo-legendary"},
        {value:"legendary",label:"Legendary"},
        {value:"mythical",label:"Mythical"}
    ]);
    populateCheckboxGroup("baby-filter",[
        {value:"non-baby",label:"Non-baby"},
        {value:"baby",label:"Baby"}
    ]);
    const forms=[...new Set(pokemonData.map(p=>String(p.regional_form||"").trim()).filter(Boolean))];
    populateCheckboxGroup("regional-form-filter",[{value:"none",label:"No regional variant"},...forms.map(form=>({value:form.toLowerCase(),label:form}))]);
    const roman=["I","II","III","IV","V","VI","VII","VIII","IX"];
    const generationOptions=[1,2,3,4,5,6,7,8,9].map(g=>({value:String(g),label:"Gen "+roman[g-1]}));
    generationOptions.push({value:"unknown",label:"Unknown"});
    populateCheckboxGroup("generation-filter",generationOptions);
    populateCheckboxGroup("species-generation-filter",generationOptions.map(option=>({...option})));
    const regionAliases={Hisui:"Sinnoh",Kitakami:"Paldea"};
    const regions=[...new Set([...pokemonData.map(p=>regionAliases[String(p.region||"").trim()]||String(p.region||"Unknown").trim()||"Unknown"),"Unknown"])].sort((x,y)=>x.localeCompare(y));
    populateCheckboxGroup("region-filter",regions.map(region=>({value:region,label:region})));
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
    const maximumFormCount = Math.max(1, ...[...formCounts.values()].map(forms => forms.size));
    populateCheckboxGroup("number-of-forms-filter", Array.from(
        { length: maximumFormCount },
        (_, index) => ({ value: String(index + 1), label: String(index + 1) })
    ));
}

function populateEvolutionFormFilters() {
    const root = document.getElementById("evolution-form-filter");
    if (!root) return;
    const options = [
        { value: "non-mega", label: "Standard Form" },
        { value: "mega", label: "Mega" }
    ];
    populateCheckboxGroup("evolution-form-filter", options);
    populateCheckboxGroup("primal-filter", [
        { value: "non-primal", label: "Non-primal" },
        { value: "primal", label: "Primal Reversion" }
    ]);
}

function updateStatSubsetSummaries(data) {
    const stats = [["hp",1,255],["attack",1,255],["defense",1,255],["sp_atk",1,255],["sp_def",1,255],["speed",1,255],["total",6,780]];
    stats.forEach(([key, sliderMin, sliderMax]) => {
        const track = document.querySelector("#stat-" + key + "-min")?.parentElement?.querySelector(".dual-range-track");
        if (!track) return;
        track.querySelectorAll(".stat-reference-marker,.stat-boxplot-whisker,.stat-boxplot-box").forEach(marker=>marker.remove());
        const values=data.map(p=>Number(p[key])).filter(Number.isFinite);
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
        {key:"total",label:"Total Stats",min:6,max:1275,color:"#34475E"}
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

function populateBiologyRangeFilters(){
 const root=document.getElementById("biology-range-filters");if(!root)return;
 [{key:"height_m",label:"Height (m)",unit:" m"},{key:"weight_kg",label:"Weight (kg)",unit:" kg"}].forEach(def=>{
  const vals=pokemonData.map(p=>Number(p[def.key])).filter(Number.isFinite),min=Math.floor(Math.min(...vals)*10)/10,max=Math.ceil(Math.max(...vals)*10)/10;
  const row=document.createElement("div");row.className="stat-range-row";const heading=document.createElement("div");heading.className="stat-range-heading";const name=document.createElement("span");name.textContent=def.label;heading.append(name);row.append(heading);
  const slider=document.createElement("div");slider.className="dual-range-slider";const track=document.createElement("div");track.className="dual-range-track";const fill=document.createElement("div");fill.className="dual-range-fill";
  const minLabel=document.createElement("output");minLabel.className="stat-handle-label stat-min-label";const maxLabel=document.createElement("output");maxLabel.className="stat-handle-label stat-max-label";
  const low=document.createElement("input");low.type="range";low.id="biology-"+def.key+"-min";low.className="dual-range-input dual-range-min";low.min=min;low.max=max;low.step=".1";low.value=min;
  const high=document.createElement("input");high.type="range";high.id="biology-"+def.key+"-max";high.className="dual-range-input dual-range-max";high.min=min;high.max=max;high.step=".1";high.value=max;
  low.setAttribute("aria-label",def.label+" minimum");high.setAttribute("aria-label",def.label+" maximum");
  const sync=changed=>{if(+low.value>+high.value){if(changed===low)high.value=low.value;else low.value=high.value;}const l=+low.value,r=+high.value,span=max-min;fill.style.left=(span?(l-min)/span*100:0)+"%";fill.style.width=(span?(r-l)/span*100:100)+"%";minLabel.textContent=l.toFixed(1)+def.unit;maxLabel.textContent=r.toFixed(1)+def.unit;minLabel.style.left=(span?(l-min)/span*100:0)+"%";maxLabel.style.left=(span?(r-min)/span*100:100)+"%";updateChart();};
  low.addEventListener("input",()=>sync(low));high.addEventListener("input",()=>sync(high));track.append(fill,minLabel,maxLabel);slider.append(track,low,high);row.append(slider);root.append(row);
  fill.style.left="0%";fill.style.width="100%";minLabel.textContent=min.toFixed(1)+def.unit;maxLabel.textContent=max.toFixed(1)+def.unit;minLabel.style.left="0%";maxLabel.style.left="100%";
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
            button.textContent = stage === 1 ? "Basic" : "Stage " + (stage - 1);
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
    if (String(mode).startsWith("category:")) {
        const key=mode.slice(9),field=typeof CATEGORICAL_FIELDS!=="undefined"?CATEGORICAL_FIELDS[key]:null;
        if(!field)return "Unknown";
        const value=field.get(p);
        return key==="stage"&&typeof evolutionStageDisplayName==="function"?evolutionStageDisplayName(value):(value===null||value===undefined||value===""?"Unknown":String(value));
    }
    switch(mode){
        case "type":return getDisplayType(p,primary,secondary)||"Unknown";
        case "stage":return typeof evolutionStageDisplayName==="function"?evolutionStageDisplayName(p.stage):String(p.stage??"Unknown");
        case "legendary":return p.is_legendary===true?"Legendary":p.is_mythical===true?"Mythical":p.is_mega!==true&&Number(p.total)===600&&Number(p.number_of_stages)===3?"Pseudo-legendary":"Standard";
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
    if (mode === "type" || mode === "category:type_1" || mode === "category:type_2" || isQuantitativeColorMode(mode)) return null;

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
    if (mode === "type" || mode === "category:type_1" || mode === "category:type_2") return palettes.types[category] || "#999999";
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
    const field = (typeof CATEGORICAL_STATS!=="undefined" ? CATEGORICAL_STATS[label] : null) || STAT_FIELDS[label];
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
    const categoryValues = [...new Set(
        data.map(p => getColorCategory(p, mode, primary, secondary))
    )];
    const categories = ["type", "category:type_1", "category:type_2"].includes(mode) ? window.sortPokemonTypes(categoryValues) : categoryValues.sort((a, b) => a.localeCompare(b));
    const categoryColors = getCategoryColorMap(mode, primary, secondary);
    const makeCategoryGroup = (label, values) => {
        const group = document.createElement("div");
        group.className = "type-legend-group";
        const heading = document.createElement("div");
        heading.className = "type-legend-heading";
        heading.textContent = label;
        const items = document.createElement("div");
        items.className = "type-legend-items";
        const legendRows = values.length > 12 ? 3 : 2;
        items.style.display = "grid";
        items.style.gridTemplateColumns = `repeat(${Math.max(1, Math.ceil(values.length / legendRows))}, minmax(0, 1fr))`;
        values.forEach(value => {
            const item = document.createElement("span");
            item.className = "pokemon-type-badge color-category-badge";
            const normalized = String(value).toLowerCase();
            item.textContent = normalized.charAt(0).toUpperCase() + normalized.slice(1);
            item.style.backgroundColor = getCategoryColor(value, mode, categoryColors);
            items.appendChild(item);
        });
        group.append(heading, items);
        return group;
    };

    // Pokémon types are already included in the Point Categories legend.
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
        } else categoryRoot.replaceChildren(makeCategoryGroup("Point Categories", categories));
    }
}

function captureFilterSnapshot() {
    const chipGroups = {};
    ["pokemon-type-filter", "type-count-filter", "evolution-stage-filter", "legendary-filter", "baby-filter", "paradox-filter", "ultra-beast-filter", "number-of-forms-filter", "regional-form-filter", "region-filter", "generation-filter", "species-generation-filter", "primal-filter", "evolution-form-filter"]
        .forEach(id => {
            chipGroups[id] = [...document.querySelectorAll("#" + id + " .filter-chip")]
                .map(button => [button.dataset.value, button.getAttribute("aria-pressed") === "true"]);
        });
    return {
        chipGroups,
        biologyRanges:Object.fromEntries(["height_m","weight_kg"].map(key=>[key,[document.getElementById("biology-"+key+"-min")?.value,document.getElementById("biology-"+key+"-max")?.value]])),
        statRanges: Object.fromEntries(["hp", "attack", "defense", "sp_atk", "sp_def", "speed", "total"].map(stat => [
            stat,
            [document.getElementById("stat-" + stat + "-min")?.value ?? "0",
             document.getElementById("stat-" + stat + "-max")?.value ?? "0"]
        ])),
        search: document.getElementById("search").value,
        hiddenTypes: [...hiddenPokemonTypes].sort(),
        selectedPokemonIds: selectedPokemonIds === null ? null : [...selectedPokemonIds].sort((a, b) => a - b),
        typeMatchMode: pokemonTypeMatchMode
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
    Object.entries(snapshot.biologyRanges||{}).forEach(([key,bounds])=>{const low=document.getElementById("biology-"+key+"-min"),high=document.getElementById("biology-"+key+"-max");if(!low||!high||!bounds[0])return;low.value=bounds[0];high.value=bounds[1];const fill=low.parentElement.querySelector(".dual-range-fill"),minLabel=low.parentElement.querySelector(".stat-min-label"),maxLabel=low.parentElement.querySelector(".stat-max-label"),min=Number(low.min),span=Number(high.max)-min,l=Number(low.value),r=Number(high.value);fill.style.left=((l-min)/span*100)+"%";fill.style.width=((r-l)/span*100)+"%";if(minLabel){minLabel.textContent=l.toFixed(1)+(key==="height_m"?" m":" kg");minLabel.style.left=((l-min)/span*100)+"%";}if(maxLabel){maxLabel.textContent=r.toFixed(1)+(key==="height_m"?" m":" kg");maxLabel.style.left=((r-min)/span*100)+"%";}});
    document.getElementById("search").value = snapshot.search;
    hiddenPokemonTypes.clear();
    snapshot.hiddenTypes.forEach(type => hiddenPokemonTypes.add(type));
    selectedPokemonIds = snapshot.selectedPokemonIds === null
        ? null
        : new Set(snapshot.selectedPokemonIds);
    pokemonTypeMatchMode = snapshot.typeMatchMode === "AND" ? "AND" : "OR";
    updateTypeMatchModeButton();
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
    const selectedStatRanges = Object.fromEntries(["hp", "attack", "defense", "sp_atk", "sp_def", "speed", "total"].map(stat => {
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
    const babyModes=getCheckedFilterValues("baby-filter");
    const regionalForms=getCheckedFilterValues("regional-form-filter");
    const regions=getCheckedFilterValues("region-filter");
    const generations=getCheckedFilterValues("generation-filter");
    const speciesGenerations=getCheckedFilterValues("species-generation-filter");
    const primalModes=getCheckedFilterValues("primal-filter");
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
            const value = Number(pokemon[stat]);
            return Number.isFinite(value) && value >= bounds[0] && value <= bounds[1];
        });

        const matchesSearch = String(pokemon.name || "").toLowerCase().includes(search);
        const stageKey = Number.isFinite(Number(pokemon.number_of_stages)) && Number.isFinite(Number(pokemon.stage))
            ? Number(pokemon.number_of_stages) + ":" + Number(pokemon.stage) : "";
        const matchesStage = selectedStages.length === 0 || selectedStages.includes(stageKey);
        const isPseudoLegendary = pokemon.is_mega !== true && Number(pokemon.total) === 600 && Number(pokemon.number_of_stages) === 3;
        const legendaryCategory = pokemon.is_legendary === true ? "legendary"
            : pokemon.is_mythical === true ? "mythical"
            : isPseudoLegendary ? "pseudo" : "standard";
        const matchesLegendary = legendaryModes.length === 0 || legendaryModes.includes(legendaryCategory);
        const matchesBaby = babyModes.length === 0 ||
            babyModes.includes(pokemon.is_baby === true ? "baby" : "non-baby");
        const form=String(pokemon.regional_form||"").trim().toLowerCase();
        const matchesRegionalForm=regionalForms.length===0||regionalForms.includes(form||"none");
        const generation = Number(pokemon.generation_introduced) || 0;
        const speciesGeneration=Number(pokemon.evolution_line_generation)||0;
        const rawRegion=String(pokemon.region||"Unknown"),canonicalRegion=({Hisui:"Sinnoh",Kitakami:"Paldea"})[rawRegion]||rawRegion;
        const matchesRegion=regions.length===0||regions.includes(canonicalRegion);
        const matchesGeneration=generations.length===0||generations.includes(generation?String(generation):"unknown");
        const matchesSpeciesGeneration=speciesGenerations.length===0||speciesGenerations.includes(speciesGeneration?String(speciesGeneration):"unknown");
        const isMega = pokemon.is_mega === true;
        const isPrimal = ["kyogre-primal", "groudon-primal"].includes(String(pokemon.pokemon_id || "").toLowerCase());
        const matchesPrimal = primalModes.length === 0 || primalModes.includes(isPrimal ? "primal" : "non-primal");
        const evolutionFormCategory = isMega ? "mega" : "non-mega";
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
            numberOfFormsModes.includes(String(nonRegionalFormCount));
        const matchesType = selectedTypes.length === 0 ||
            (pokemonTypeMatchMode === "AND"
                ? selectedTypes.every(type => types.includes(type))
                : selectedTypes.some(type => types.includes(type)));

        const matchesBiology=["height_m","weight_kg"].every(field=>{const min=Number(document.getElementById("biology-"+field+"-min")?.value),max=Number(document.getElementById("biology-"+field+"-max")?.value),value=Number(pokemon[field]);return Number.isFinite(value)&&value>=min&&value<=max;});
        return matchesType && matchesTypeCount && matchesStats && matchesBiology && matchesSearch &&
            matchesStage && matchesLegendary && matchesBaby && matchesParadox && matchesUltraBeast &&
            matchesNumberOfForms && matchesRegionalForm && matchesRegion && matchesGeneration && matchesSpeciesGeneration && matchesPrimal && matchesEvolutionForm;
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
// Total Stats is derived from the six base stats; PCA itself uses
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
            ) / Math.max(1, values.length)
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
// Total Stats is the average of the six raw stats. Its standardized
// projection is unchanged by the common 1/6 scaling factor.

function getComponentProjection(
    stat,
    eigenvector,
    statistics
) {

    if (PCA_FEATURES.includes(stat)) {

        return eigenvector[PCA_FEATURES.indexOf(stat)];
    }

    if (stat === "Total Stats") {

        const totalSD =
            6 * statistics["Total Stats"].standardDeviation;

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

    if (!pca || !["Total Stats", ...PCA_FEATURES].includes(xStat) || !["Total Stats", ...PCA_FEATURES].includes(yStat)) return [];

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
    if (!pca || !["Total Stats", ...PCA_FEATURES].includes(xStat) || !["Total Stats", ...PCA_FEATURES].includes(yStat)) return [];

    const projection = stat => {
        if (PCA_FEATURES.includes(stat)) {
            const v = Array(6).fill(0);
            v[PCA_FEATURES.indexOf(stat)] = 1;
            return v;
        }
        if (stat === "Total Stats") {
            return PCA_FEATURES.map(feature =>
                statistics[feature].standardDeviation /
                (6 * statistics["Total Stats"].standardDeviation)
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
            x, y, mode: "lines", type: "scatter", legend: "legend4",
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
        : stat === "Total Stats"
            ? PCA_FEATURES.map(feature => statistics[feature].standardDeviation / (6 * statistics["Total Stats"].standardDeviation))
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
            legend: "legend2",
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


// =========================================
// POKEMON SCATTER TRACES
// =========================================

function createPokemonTraces(visualData, xStat, yStat, statistics, standardized) {
    const hoverCoordinateFormat = standardized ? ".2f" : ".0f";
    const primary = getSelectedPokemonTypes()[0] || "all";
    const secondary = "all";
    const mode = document.getElementById("color-by").value;
    const makeEllipse = (points, color, category) => {
        if (points.length < 2) return null;
        const meanX = points.reduce((sum, point) => sum + point.x, 0) / points.length;
        const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length;
        const covXX = points.reduce((sum, point) => sum + (point.x - meanX) ** 2, 0) / points.length;
        const covYY = points.reduce((sum, point) => sum + (point.y - meanY) ** 2, 0) / points.length;
        const covXY = points.reduce((sum, point) => sum + (point.x - meanX) * (point.y - meanY), 0) / points.length;
        const angle = 0.5 * Math.atan2(2 * covXY, covXX - covYY);
        const root = Math.sqrt(Math.max(0, ((covXX - covYY) / 2) ** 2 + covXY ** 2));
        const major = Math.sqrt(Math.max(0, (covXX + covYY) / 2 + root));
        const minor = Math.sqrt(Math.max(0, (covXX + covYY) / 2 - root));
        const x = [], y = [];
        for (let step = 0; step <= 96; step++) {
            const t = step / 96 * Math.PI * 2;
            const u = major * Math.cos(t), v = minor * Math.sin(t);
            x.push(meanX + u * Math.cos(angle) - v * Math.sin(angle));
            y.push(meanY + u * Math.sin(angle) + v * Math.cos(angle));
        }
        const hex = color.match(/^#([0-9a-f]{6})$/i)?.[1];
        const fillcolor = hex
            ? "rgba(" + [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16)).join(",") + ",0.13)"
            : "rgba(101,214,209,0.13)";
        return {
            meta: { traceRole: "categorySpread", category },
            x, y, mode: "lines", type: "scatter", showlegend: false,
            line: { color, width: 1.6 },
            fill: "toself", fillcolor, hoverinfo: "skip"
        };
    };
    const makeCentroid = (points, color, category, extra = {}) => {
        if (!points.length) return null;
        const meanX = points.reduce((sum, point) => sum + point.x, 0) / points.length;
        const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length;
        return {
            meta: { traceRole: "categoryMean", category },
            x: [meanX], y: [meanY], mode: "markers", type: "scatter",
            name: category + " centroid", showlegend: false,
            marker: { color, size: 17, symbol: "diamond", line: { color: "#ffffff", width: 1.5 }, ...extra },
            text: [category + " centroid (n = " + points.length + ")"],
            hovertemplate: "%{text}<br>%{x:" + hoverCoordinateFormat + "}, %{y:" + hoverCoordinateFormat + "}<extra></extra>"
        };
    };

    if (isQuantitativeColorMode(mode)) {
        const scale = getQuantitativeColorScale(mode);
        const points = visualData.map(p => ({
            pokemon: p,
            x: getCoordinateValue(p, xStat, statistics, standardized),
            y: getCoordinateValue(p, yStat, statistics, standardized),
            z: getQuantitativeColorValue(p, mode)
        })).filter(p => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z));
        if (scatterLayerMode === "pokemon") return [{
            meta: { traceRole: "pokemonContinuous" },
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
                line: { color: "#ffffff55", width: 0.5 }
            },
            showlegend: false, hoverinfo: "none"
        }];
        if (!points.length) return [];
        const meanZ = points.reduce((sum, point) => sum + point.z, 0) / points.length;
        if (scatterLayerMode === "centroids") {
            return [makeCentroid(points, "#65d6d1", "Overall", {
                color: meanZ, cmin: scale.min, cmax: scale.max,
                colorscale: CONTINUOUS_COLOR_SCALE, showscale: true,
                colorbar: quantitativeColorbar(mode)
            })].filter(Boolean);
        }
        return [makeEllipse(points, "#65d6d1", "Overall")].filter(Boolean);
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
        const points = members.map(pokemon => ({
            pokemon,
            x: getCoordinateValue(pokemon, xStat, statistics, standardized),
            y: getCoordinateValue(pokemon, yStat, statistics, standardized)
        })).filter(point => Number.isFinite(point.x) && Number.isFinite(point.y));
        if (scatterLayerMode === "pokemon") {
            traces.push({
                meta: { traceRole: "pokemonCategory", category },
                x: points.map(point => point.x), y: points.map(point => point.y),
                text: points.map(point => point.pokemon.name),
                customdata: points.map(({pokemon:p}) => [
                    p.type_1, p.type_2, p.total, p.hp, p.attack, p.defense,
                    p.sp_atk, p.sp_def, p.speed,
                    p.image_url || `../${p.image_file_path}`,
                    p.pokedex_number, pokemonRowIds.get(p)
                ]),
                mode: "markers", type: "scatter", name: category,
                showlegend: false,
                marker: { color, size: 9, opacity: 0.8, line: { color: "#ffffff55", width: 0.5 } },
                hoverinfo: "none"
            });
        } else if (scatterLayerMode === "centroids") {
            const trace = makeCentroid(points, color, category);
            if (trace) traces.push(trace);
        } else {
            const trace = makeEllipse(points, color, category);
            if (trace) traces.push(trace);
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

    // Fixed, zero-anchored bins keep comparisons stable across filters.
    // Raw stats use 10-point bins; z-scores and PCA scores use quarter-unit bins.
    const isPcaScore = /^PC\d+$/.test(String(stat));
    const binSize = (standardized || isPcaScore) ? 0.25 : 10;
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
        hovertemplate: (standardized || isPcaScore)
            ? `${stat}: [%{customdata[0]:.2f}, %{customdata[1]:.2f}]<br>Pokémon: %{customdata[2]}<extra></extra>`
            : `${stat}: [%{customdata[0]:.0f}, %{customdata[1]:.0f}]<br>Pokémon: %{customdata[2]}<extra></extra>`
    } : {
        type: "bar",
        x: scaledCounts,
        y: centers,
        width: binSize * 0.96,
        customdata: binDetails,
        orientation: "h",
        hovertemplate: (standardized || isPcaScore)
            ? `${stat}: [%{customdata[0]:.2f}, %{customdata[1]:.2f}]<br>Pokémon: %{customdata[2]}<extra></extra>`
            : `${stat}: [%{customdata[0]:.0f}, %{customdata[1]:.0f}]<br>Pokémon: %{customdata[2]}<extra></extra>`
    };
    trace.marker = { color, line: { color: "#152338", width: 1 } };
    trace.opacity = 0.88;

    const sharedMargins = { l: 5, r: 5, t: 12, b: 265 };
    const layout = {
        autosize: true,
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: { color: "#9aabc0", size: 9, family: "Manrope, sans-serif" },
        showlegend: false,
        margin: orientation === "v" ? { l: 157, r: 120, t: 8, b: 5 } : sharedMargins,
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
        margin: { l: 55, r: 18, t: 12, b: 265, autoexpand: false },

        xaxis: {
            title: { text: "" },
            range: xRange,
            constrain: "domain",
            gridcolor: "#29394f",
            zerolinecolor: "#29394f"
        },

        yaxis: {
            title: {
                text: standardized ? `${statDisplayLabel(yStat)} (z-score)` : statDisplayLabel(yStat),
                font: { size: 14, color: "#c5d0de", family: "Manrope, sans-serif" }
            },
            range: yRange,
            scaleanchor: "x",
            scaleratio: 1,
            constrain: "domain",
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
            title: { text: "2×2 PCA Components" },
            orientation: "h", x: 0, y: -0.14,
            bgcolor: "rgba(0,0,0,0)", font: { color: "#c5d0de", size: 10 }
        },
        legend3: {
            title: { text: "6×6 PCA Projection Components" },
            orientation: "h", x: 0, y: -0.34,
            bgcolor: "rgba(0,0,0,0)", font: { color: "#c5d0de", size: 10 }
        },
        legend4: {
            title: { text: "6×6 PCA Projection Confidence Regions" },
            orientation: "h", x: 0, y: -0.44,
            bgcolor: "rgba(0,0,0,0)", font: { color: "#c5d0de", size: 10 }
        },
        legend5: {
            title: { text: "2×2 PCA Confidence Regions" },
            orientation: "h", x: 0, y: -0.24,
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
        xref: "paper", yref: "paper", x: 0.84, y: 0.97,
        xanchor: "right", yanchor: "top", showarrow: false,
        bgcolor: "rgba(8,18,31,.82)", bordercolor: "#34475e",
        borderwidth: 1, borderpad: 4,
        font: { size: 10, color: "#f1f5fb" }
    }];

    const chartElement = document.getElementById(chartId);
    if (!chartElement) return Promise.resolve();
    const chartSize = document.getElementById("quantitative-plot-type")?.value === "marginal" ? 750 : 680;
    const chartContainer = chartElement.closest(".scatter-container");
    if (chartContainer) {
        chartContainer.style.display = "block";
        chartContainer.style.width = chartSize + "px";
        chartContainer.style.minWidth = chartSize + "px";
        chartContainer.style.height = chartSize + "px";
        chartContainer.style.minHeight = chartSize + "px";
    }
    chartElement.style.display = "block";
    chartElement.style.position = "relative";
    chartElement.style.width = chartSize + "px";
    chartElement.style.minWidth = chartSize + "px";
    chartElement.style.height = chartSize + "px";
    chartElement.style.minHeight = chartSize + "px";
    const measuredWidth = chartElement.getBoundingClientRect().width ||
        chartContainer?.getBoundingClientRect().width ||
        chartElement.parentElement?.getBoundingClientRect().width || 800;
    return Plotly.react(chartElement, traces, {
        ...layout,
        autosize: false,
        width: Math.max(320, Math.floor(measuredWidth)),
        height: chartSize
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

    let hosts = [...section.querySelectorAll(
        '[role="img"], .profile-chart, .marginal-plot, .pairplot-chart, #facet-grid-panels'
    )];
    hosts = hosts.filter(host => !hosts.some(other => other !== host && other.contains(host)));
    if (!hosts.length) hosts = [...section.querySelectorAll(
        ".categorical-chart-panel, .marginal-chart, .single-variable-charts"
    )];
    hosts.forEach(host => {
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
    });
}

// =========================================
// UPDATE DASHBOARD
// =========================================

function updateChart() {
    trackFilterHistory();
    const generation = ++renderGeneration;
    suppressSelectionEvents = true;
    const visualData = getFilteredPokemon();
    if (typeof syncProfilePokemonOptions === "function") syncProfilePokemonOptions(visualData);
    const analysisData = getAnalysisPokemon(visualData);
    updateStatSubsetSummaries(analysisData);
    const globalCount = document.getElementById("global-selected-count");
    if (globalCount) {
        const currentCount = globalCount.querySelector(".global-selected-current");
        const totalCount = globalCount.querySelector(".global-selected-total");
        if (currentCount) currentCount.textContent = analysisData.length.toLocaleString();
        if (totalCount) totalCount.textContent = pokemonData.length.toLocaleString();
        const fraction = pokemonData.length
            ? Math.max(0, Math.min(1, analysisData.length / pokemonData.length))
            : 0;
        // Blend continuously from red (0%) through yellow (50%) to green (100%).
        const red = [248, 113, 113];
        const yellow = [250, 204, 21];
        const green = [74, 222, 128];
        const blendPosition = fraction * 2;
        const startColor = blendPosition <= 1 ? red : yellow;
        const endColor = blendPosition <= 1 ? yellow : green;
        const blend = blendPosition <= 1 ? blendPosition : blendPosition - 1;
        const rgb = startColor.map((channel, index) =>
            Math.round(channel + (endColor[index] - channel) * blend)
        );
        if (currentCount) {
            currentCount.style.color = `rgb(${rgb.join(", ")})`;
            currentCount.removeAttribute("data-level");
        }
    }

    if (activeExplorerPage === "pokemon-profile-explorer") {
        updateNoResultsOverlay(analysisData.length === 0);
        updateCategoricalExplorer(pokemonData, activeExplorerPage);
        suppressSelectionEvents = false;
        return;
    }
    const fractionLabel = document.getElementById("population-fraction");
    if (fractionLabel) {
        fractionLabel.textContent = `${analysisData.length.toLocaleString()} / ${pokemonData.length.toLocaleString()} Pokémon`;
        fractionLabel.title = "Pokémon in the active analysis subset / total Pokémon in the dataset";
    }
    updateNoResultsOverlay(analysisData.length === 0);
    if (activeExplorerPage === "pca-explorer") {
        if (typeof updatePcaExplorer === "function") updatePcaExplorer(analysisData);
        suppressSelectionEvents = false;
        return;
    }
    if (analysisData.length === 0 && activeExplorerPage !== "single-pokemon-explorer") {
        suppressSelectionEvents = false;
        return;
    }

    const xStat = document.getElementById("x-axis").value;
    const yStat = document.getElementById("y-axis").value;
    const standardized = isStandardizedView;

    // Use one reference population consistently for z-scores, mean lines,
    // regression coordinates, and both PCA systems.
    const referenceData = standardizationMethod === "full"
        ? pokemonData
        : (analysisData.length ? analysisData : pokemonData);
    standardizationReference = calculateStandardization(referenceData);
    standardizationReferenceInfo = {
        label: standardizationMethod === "full" ? "Full Pokédex" : "Current filtered subset",
        count: referenceData.length
    };
    if (typeof ensurePca6x6Scores === "function") ensurePca6x6Scores(analysisData);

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
    if (status) status.textContent = standardizationMethod === "full" ? "Full Pokédex reference" : "Current subset reference";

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
            const scatterSize = quantitativeMode === "marginal" ? 750 : 680;
            const container=scatter?.closest(".scatter-container");
            if(container) {
                container.style.display="block";
                container.style.width=scatterSize+"px";
                container.style.minWidth=scatterSize+"px";
                container.style.height=scatterSize+"px";
                container.style.minHeight=scatterSize+"px";
            }
            if(scatter) {
                scatter.style.display="block";
                scatter.style.width=scatterSize+"px";
                scatter.style.minWidth=scatterSize+"px";
                scatter.style.height=scatterSize+"px";
                scatter.style.minHeight=scatterSize+"px";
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
        if (["single-dotplot-chart","single-boxplot-chart","single-violin-chart"].includes(chartId)) {
            const stat = document.getElementById("single-variable-stat")?.value || "Stat";
            coordinate.textContent = stat + (isStandardizedView ? " (z-score)" : "") + ": " + Number(custom[0]).toFixed(statDigits);
        } else if (chartId === "pairplot-chart" || chartId.startsWith("facet-chart-")) {
            coordinate.textContent = custom[0] + ": " + Number(custom[2]).toFixed(statDigits) + "\n" + custom[1] + ": " + Number(custom[3]).toFixed(statDigits);
            coordinate.style.whiteSpace = "pre-line";
        } else if (chartId === "three-variable-chart") {
            coordinate.textContent = [0,2,4].map(index => custom[index] + ": " + custom[index+1]).join("\n");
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
        if ((chartId === "mixed-chart" || chartId === "three-variable-chart") && event.event &&
            Number.isFinite(event.event.clientX) && Number.isFinite(event.event.clientY)) {
            const pointer = event.event;
            const containerRect = container.getBoundingClientRect();
            const width = card.offsetWidth || 220, height = card.offsetHeight || 220;
            card.style.left = Math.max(5, Math.min(pointer.clientX - containerRect.left + 14, container.clientWidth - width - 5)) + "px";
            card.style.top = Math.max(5, Math.min(pointer.clientY - containerRect.top + 14, container.clientHeight - height - 5)) + "px";
            return;
        }
        if (chartId === "three-variable-chart") {
            card.style.left = "5px";
            card.style.top = "5px";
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

    ["pokemon-type-filter","type-count-filter","evolution-stage-filter","evolution-form-filter","legendary-filter","baby-filter","paradox-filter","ultra-beast-filter","number-of-forms-filter","regional-form-filter","region-filter","generation-filter","species-generation-filter","primal-filter"].forEach(id=>{
        const root=document.getElementById(id);
        root.querySelectorAll(".filter-chip").forEach(button => button.setAttribute("aria-pressed", "true"));
        syncFilterChipGroup(root);
    });
    syncPokemonTypeToggleButton();
    pokemonTypeMatchMode = "OR";
    updateTypeMatchModeButton();
    document.getElementById("color-by").value="type";
    const threeVariableColorBy = document.getElementById("three-variable-color-by");
    if (threeVariableColorBy) threeVariableColorBy.value = "type";
    scatterLayerMode = "pokemon";
    ["pokemon", "centroids", "ellipses"].forEach(mode => {
        const button = document.getElementById(mode + "-layer-button");
        if (!button) return;
        const active = mode === "pokemon";
        button.classList.toggle("active", active);
        button.setAttribute("aria-pressed", String(active));
    });
    syncScatterLayerControls();

    ["hp", "attack", "defense", "sp_atk", "sp_def", "speed", "total"].forEach(stat => {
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

    ["height_m","weight_kg"].forEach(key=>{const low=document.getElementById("biology-"+key+"-min"),high=document.getElementById("biology-"+key+"-max");if(!low||!high)return;low.value=low.min;high.value=high.max;const fill=low.parentElement.querySelector(".dual-range-fill"),minLabel=low.parentElement.querySelector(".stat-min-label"),maxLabel=low.parentElement.querySelector(".stat-max-label");fill.style.left="0%";fill.style.width="100%";if(minLabel){minLabel.textContent=Number(low.min).toFixed(1)+(key==="height_m"?" m":" kg");minLabel.style.left="0%";}if(maxLabel){maxLabel.textContent=Number(high.max).toFixed(1)+(key==="height_m"?" m":" kg");maxLabel.style.left="100%";}});
    document.getElementById("search").value = "";

    document.getElementById("x-axis").value = "Attack";
    document.getElementById("y-axis").value = "Defense";
    isStandardizedView = false;
    standardizationMethod = "subset";
    document.querySelectorAll("[data-display-scale-select]").forEach(select => { select.value = "raw"; });
    document.getElementById("view-description").textContent = "Original Pokémon base-stat values";

    hiddenPokemonTypes.clear();
    selectedPokemonIds = null;

    // Reset the statistical reference population to the complete Pokédex.
    standardizationMethod = "subset";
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
