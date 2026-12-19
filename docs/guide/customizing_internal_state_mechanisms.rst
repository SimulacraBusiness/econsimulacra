Customizing Internal-State Mechanisms
=====================================

EconSimulacra can turn an agent's recent experiences into a compact memory
representation and, optionally, attach stress scores to that representation.
Both behaviors are configured under the ``MemoryHandler`` service. This page
shows how to select the built-in stress signals, tune them, and plug in a
project-specific representation without changing EconSimulacra itself.

Start with a stress-aware memory service
----------------------------------------

Add the memory service key to ``environment.service``, then configure the
service at the top level. ``StressAwareSummarizer`` extends
``MemorySummarizer`` and delegates stress calculation to ``StressCalculator``:

.. code-block:: json

   {
       "environment": {
           "service": ["memoryHandler"]
       },
       "memoryHandler": {
           "type": "MemoryHandler",
           "memoryLength": 48,
           "numObs": 48,
           "memorySummarizer": {
               "type": "StressAwareSummarizer",
               "relativeThresholdForPriceChange": 0.02,
               "stressCalculator": {
                   "type": "StressCalculator",
                   "stressTypes": [
                       "sleep_history",
                       "consumption_history",
                       "move_history",
                       "state_evaluation_history",
                       "obs_history"
                   ],
                   "item2Weight": {
                       "Yen": 0.0,
                       "Rice": 10.0,
                       "Apple": 1.0
                   },
                   "maxMagnitude": 100,
                   "toleranceThresholdForStress": 20
               }
           }
       }
   }

``memoryLength`` bounds each stored history. ``numObs`` separately bounds the
number of observation records; it often needs to be larger because several
observation kinds can be recorded in one step. ``item2Weight`` is currently a
required ``StressCalculator`` field, even when ``consumption_history`` is not
selected. If consumption stress is selected, give every consumable item that
can occur in the history a weight.

Configuring stress types
------------------------

``stressTypes`` is a list of history field names. The built-in calculator
currently implements these values:

.. list-table:: Built-in stress signals
   :header-rows: 1
   :widths: 28 72

   * - Value
     - Signal
   * - ``sleep_history``
     - Recent sleep duration and regularity relative to their targets.
   * - ``consumption_history``
     - Time-decayed, item-weighted consumption relative to a target quantity.
   * - ``move_history``
     - Time-decayed walking distance relative to a target, reduced by home
       comfort when the agent is at its initial position.
   * - ``state_evaluation_history``
     - A weighted combination of buying power, relative wealth, and recent
       wealth drawdown.
   * - ``obs_history``
     - The latest observed number of nearby agents relative to a target.

Remove a value to disable that score, or use an empty list to retain the
stress-aware summarizer without emitting built-in stress fields. The resulting
memory uses ``<history>_stress`` and ``<history>_stress_reason`` keys. Other
histories are summarized by ``MemorySummarizer``, but the built-in
``StressCalculator`` returns no stress score for them. Adding an arbitrary
history name to ``stressTypes`` does not implement a new stress function; use a
custom calculator or summarizer for that case.

Adjusting stress parameters
---------------------------

Parameters live beside ``stressTypes`` in the ``stressCalculator`` object.
The most commonly tuned values are:

.. list-table:: Shared and domain-specific parameters
   :header-rows: 1
   :widths: 32 16 52

   * - Key
     - Default
     - Effect
   * - ``maxMagnitude``
     - ``100``
     - Upper bound of every emitted stress score.
   * - ``toleranceThresholdForStress``
     - ``0.1``
     - Score threshold, on the ``0`` to ``maxMagnitude`` scale, below which a
       condition is generally reported as acceptable. Exact score handling is
       signal-specific.
   * - ``targetSleepDuration``
     - ``8.0``
     - Desired sleep in ``windowSizeForSleep``. With datetime-valued simulation
       time, both values are interpreted in hours; otherwise they use steps.
   * - ``windowSizeForSleep``
     - ``24``
     - Retrospective sleep window.
   * - ``durationWeightForSleep`` /
       ``regularityWeightForSleep``
     - ``0.8`` / ``0.2``
     - Relative weights of sleep deficiency and schedule irregularity. The
       implementation normalizes the pair.
   * - ``targetConsumptionQuantity``
     - ``10``
     - Target for weighted, decayed consumption.
   * - ``windowSizeForConsumption``
     - ``10``
     - Number of recent steps considered for consumption.
   * - ``timeDecayForConsumption``
     - ``0.8``
     - Per-step multiplier for older consumption. Values nearer ``1`` retain
       influence longer.
   * - ``targetMoveDistance``
     - ``5.0``
     - Target time-decayed walking distance.
   * - ``windowSizeForMove`` / ``timeDecayForMove``
     - ``10`` / ``0.8``
     - Retrospective movement window and per-step multiplier.
   * - ``homeComfortWeight``
     - ``0.2``
     - Fraction by which movement stress is reduced at the initial position;
       valid values are from ``0`` to ``1``.
   * - ``targetBuyingPower``
     - ``100.0``
     - Desired buying-power level.
   * - ``targetRelativeWealth`` /
       ``targetWealthGrowth``
     - ``-0.1`` / ``0.0``
     - Comparison and recent-growth targets for economic stress.
   * - ``windowSizeForStateEvaluation``
     - ``10``
     - Window used to measure recent wealth change.
   * - ``buyingPowerWeight`` /
       ``relativeWealthWeight`` /
       ``wealthDrawdownWeight``
     - ``1.0`` / ``0.6`` / ``0.2``
     - Contributions of the three economic-stress components.
   * - ``targetNumNearby``
     - ``3``
     - Desired number of nearby agents for observation stress.

For example, this configuration keeps consumption events influential for
longer, evaluates a wider window, and reports only scores of at least 25 as
stressful:

.. code-block:: json

   {
       "windowSizeForConsumption": 24,
       "timeDecayForConsumption": 0.95,
       "targetConsumptionQuantity": 15,
       "toleranceThresholdForStress": 25
   }

Keep targets, windows, and item weights in the units produced by the model.
Changing ``maxMagnitude`` also changes the scale on which
``toleranceThresholdForStress`` is interpreted.

``relativeThresholdForPriceChange`` belongs to ``memorySummarizer``, not
``stressCalculator``. It defaults to ``0.01`` and controls which relative
price changes are large enough to appear in the ordinary observation summary;
it does not set a stress threshold.

Implementing custom experience representations
-----------------------------------------------

Subclass ``MemorySummarizer`` when the model needs additional or differently
formatted experience fields. The constructor signature is already compatible
with the factory, so a subclass that does not need extra initialization can
inherit it unchanged. Override ``summarize_memory`` for a whole-memory
representation, call ``super()`` when the standard history summaries should be
retained, and return JSON-serializable values:

.. code-block:: python

   # my_project/memory.py
   from econsimulacra.memory import AgentMemory, MemorySummarizer


   class GoalAwareMemorySummarizer(MemorySummarizer):
       """Add a compact signal derived from the agent's recent experience."""

       def summarize_memory(self, agent_memory: AgentMemory) -> dict[str, str]:
           summary = super().summarize_memory(agent_memory)
           recent_consumption = list(agent_memory.consumption_history)[-3:]
           summary["recent_consumption_items"] = ", ".join(
               item.item_name for item in recent_consumption
           ) or "none"
           return summary


``MemorySummarizer.summarize_memory`` produces the mapping consumed by the
memory observation provider. For per-history enrichment, subclasses can
instead override the ``_postprocess_summary(field_name, history,
base_summary)`` hook and return extra fields. Override ``sync_time`` only when
the custom representation maintains a time-dependent component; call
``super().sync_time(...)`` so the base timestamps remain current.

To preserve built-in stress fields as well as adding a custom representation,
derive from ``StressAwareSummarizer`` and call its ``summarize_memory`` (or its
``_postprocess_summary``) via ``super()``.

Registering custom modules
--------------------------

The JSON ``type`` value is a class name, not a Python import path. Import the
class in the simulation entry point and register the class object before the
first call to ``simulate``:

.. code-block:: python

   import asyncio
   from pathlib import Path

   from econsimulacra import Simulator
   from econsimulacra.envs import Environment
   from my_project.memory import GoalAwareMemorySummarizer

   simulator = Simulator(
       config=Path("config.json"),
       env_class=Environment,
   )
   simulator.register_classes([GoalAwareMemorySummarizer])
   asyncio.run(simulator.simulate(seed=42))

Then select it by its exact class name in JSON:

.. code-block:: json

   {
       "memoryHandler": {
           "type": "MemoryHandler",
           "memoryLength": 48,
           "memorySummarizer": {
               "type": "GoalAwareMemorySummarizer",
               "relativeThresholdForPriceChange": 0.02
           }
       }
   }

The same registration mechanism applies to a custom stress calculator. Give
its constructor the factory-compatible signature ``(config, prng,
registered_classes)``, register the class, and put its exact class name in
``memorySummarizer.stressCalculator.type``. Class names must be unambiguous:
registering a custom class with the same name as a built-in class makes lookup
fail rather than silently choosing one.
