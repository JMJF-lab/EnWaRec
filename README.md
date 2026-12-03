## 🎯 Project Objectives (University of Oviedo)

The research activities conducted at the **University of Oviedo** within the **EnWaRec** framework aim to develop an integrated, physics-based and data-driven approach to understanding calcium carbonate scaling and progressive hydraulic clogging in industrial water pipeline networks. The project focuses on connecting aqueous geochemistry, mineral precipitation, particle transport, deposition processes, and predictive modelling.

The main research objectives are:

1. **Thermodynamic Characterization of Scaling**

   Implement geochemical equilibrium modelling using **PHREEQC** to investigate calcium carbonate (\(\text{CaCO}_3\)) saturation, aqueous speciation, and precipitation potential under different operating conditions. The analysis considers the effects of temperature, pH, calcium concentration, dissolved inorganic carbon, alkalinity, and other relevant aqueous components. Temperature-dependent behaviour is investigated over the range of **20–80 °C**, with particular attention to saturation indices and the chemical conditions governing mineral precipitation.

2. **Bulk Precipitation and Crystallization Modelling**

   Develop kinetic descriptions of calcium carbonate precipitation, incorporating supersaturation, nucleation and crystal growth processes. The framework links thermodynamic conditions to the evolution of precipitated solid mass and the changing chemical state of the water. This provides the basis for investigating how bulk precipitation can contribute to subsequent particle transport and mineral deposition.

3. **Spatio-Temporal Simulation of Pipeline Transport and Clogging**

   Develop coupled physical models to simulate the transport of suspended mineral particles and their deposition along pipeline networks. The simulations account for flow conditions, residence time, axial transport, particle deposition and detachment, and pipe geometry. Particular attention is given to bends and elbows, where changes in flow direction and local hydrodynamic conditions may influence deposition patterns and the progressive accumulation of mineral material.

4. **Integrated EnWaRec Global Dataset**

   Build a traceable dataset by integrating the outputs of the thermodynamic, precipitation, transport, and deposition models. The dataset combines computationally generated results with relevant experimental information from the literature, while preserving the distinction between experimental measurements, model-generated data, and derived quantities. Its structure supports spatial and temporal analyses and provides a consistent computational basis for subsequent predictive modelling.

5. **Deep Learning Predictive Framework**

   Develop and evaluate a Long Short-Term Memory (LSTM) neural network to predict the temporal evolution of mineral deposit thickness from relevant physicochemical, hydraulic, and geometric variables. The initial implementation uses temporal sequences extracted from the EnWaRec Global Dataset and evaluates generalization to a pipe-curvature condition excluded from training. Model performance is assessed using regression metrics and comparison with a persistence baseline.

6. **Scientific Traceability and Future Experimental Validation**

   Maintain reproducibility and traceability throughout the modelling workflow, including the assumptions, input parameters, computational outputs, and validation checks associated with each stage. The framework is designed to support future comparison with controlled experimental measurements and, ultimately, contribute to improved scaling assessment and maintenance planning in industrial water circuits.

### Current Research Scope

The current EnWaRec framework integrates:

- **Geochemical equilibrium:** PHREEQC-based calculations and refined equilibrium maps.
- **Precipitation kinetics:** bulk calcium carbonate precipitation and solid-mass evolution.
- **Hydraulic transport:** residence-time-dependent transport, particle deposition, and detachment.
- **Geometrical deposition:** comparison of straight pipe sections and curved geometries, including elbows.
- **Dataset integration:** the audited EnWaRec Global Dataset.
- **Predictive modelling:** an initial LSTM implementation evaluated against computationally generated data.

**Important distinction:** The current computational dataset is primarily physics-based and model-generated. Experimental FCP information and literature data provide separate reference evidence; they should not be interpreted as direct experimental validation of the complete pipeline model or the LSTM predictions.e of acting as reliable predictive engines for real-time industrial monitoring and proactive maintenance planning.
