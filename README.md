# Control de un reactor CSTR con aprendizaje por refuerzo

Trabajo final de Introducción a la Inteligencia Artificial. Samuel Parra Echagüe, Universidad Miguel Hernández de Elche, curso 2026/2027.

El agente ajusta la temperatura de camisa para que la concentración siga un cambio de 0,85 a 0,90 mol/L. El entorno es el CSTR de `pc-gym==0.1.8`. Se comparan Q-learning tabular, DQN y Double DQN con dos referencias, un agente aleatorio y un controlador predictivo con acciones continuas.

[Memoria compilada](report/memoria.pdf) · [Métricas finales](results/raw/final_metrics_table.csv) · [Gemelo Digital 3D Térmico del Reactor CSTR](demo/reactor_cstr_3d.html) · [Guion oral](docs/GUION_DEFENSA.md)

## Instalación

Se usaron Python 3.11 y CPU Apple Silicon. Para compilar la memoria se necesita LaTeX con `latexmk`, BibTeX y Babel en español. Ejecuta los comandos de Python desde la raíz de la copia.

```bash
git clone https://github.com/echeguate/cstr-rl-pcgym.git
cd cstr-rl-pcgym
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/verify_step.py
```

## Reproducir experimentos

Cada comando lee los parámetros de [configs](configs/) y guarda los resultados en [results/raw](results/raw/). Los barridos entrenan 125 políticas cada uno. La duración depende del procesador y del número de procesos disponibles.

```bash
.venv/bin/python scripts/explorar_cstr.py
.venv/bin/python -m src.agents.random_baseline
.venv/bin/python -m src.agents.oracle_baseline
.venv/bin/python -m scripts.qlearning_base
.venv/bin/python -m scripts.dqn_base
.venv/bin/python -m scripts.compare_dqn
.venv/bin/python -m scripts.sweep_qlearning
.venv/bin/python -m scripts.sweep_ddqn
.venv/bin/python -m scripts.ablation_study
.venv/bin/python -m scripts.final_evaluation
```

La comparación final reutiliza los ajustes elegidos en los barridos. Los tres agentes entrenados usan cinco semillas de entrenamiento y se evalúan después con ε = 0 y cinco semillas separadas. Como los barridos emplean esas mismas semillas de evaluación, la corrida final mide reproducibilidad bajo el mismo protocolo.

## Regenerar figuras, tabla y memoria

Los datos y pesos necesarios vienen incluidos. Estos comandos pueden ejecutarse directamente para regenerar los resultados visuales.

```bash
MPLBACKEND=Agg .venv/bin/python scripts/diagnostico_sobreestimacion.py
MPLBACKEND=Agg .venv/bin/python scripts/plot_learning_curves.py
MPLBACKEND=Agg .venv/bin/python scripts/plot_sweeps.py
.venv/bin/python scripts/final_metrics.py
MPLBACKEND=Agg .venv/bin/python -m scripts.plot_policy
MPLBACKEND=Agg .venv/bin/python scripts/demo_reactor.py
(cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error memoria.tex)
```

Para ver la trayectoria guardada reproducirse en una ventana de Matplotlib, ejecuta `.venv/bin/python scripts/demo_reactor.py --live` con un backend gráfico disponible.

## Gemelo Digital 3D Térmico del Reactor CSTR

Abre [el visor 3D](demo/reactor_cstr_3d.html) en un navegador de escritorio. Funciona sin internet ni servidor. Arrastra para girar, usa la rueda para acercarte y alterna entre el exterior y el corte. Pulsa **Reproducir** o avanza hasta el paso 50 (12,50 min) para ver el cambio de consigna.

El visor reproduce la evaluación 2026 de cinco controladores. Para cada método aprendido se elige el entrenamiento con retorno medio mediano entre las cinco semillas. Las métricas se acumulan hasta el cursor. La tabla de la memoria resume el conjunto de corridas. La temperatura y el color representan medias de fluidos perfectamente mezclados. La geometría, los flujos y el recorrido de la válvula son esquemáticos.

En **Modo manual**, usa ← y → para elegir la siguiente temperatura de camisa. Avanzar integra los balances del CSTR mediante el método del punto medio. Si retrocedes y cambias la acción, el visor recalcula el futuro desde ese instante. Esta simulación local es didáctica. Las evaluaciones de la memoria se ejecutaron con pc-gym.

Para renovar los datos incrustados tras regenerar los modelos y resultados, ejecuta `.venv/bin/python -m scripts.export_demo_3d_data`. El exportador contrasta los retornos con los episodios guardados antes de actualizar el HTML.
