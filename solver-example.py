"""
An example of AoA scan for an airfoil in a wind tunnel. 
Steps:
  1. Run case
  2. Delete interface
  3. Rotate airfoil
  4. Create interface again
In every simulation, residual and monitor plots are saved. At the end of all simulations, lift vs aoa table is saved as csv.
"""

import ansys.fluent.core as pyfluent
import numpy as np
import csv
import matplotlib.pyplot as plt

model = 'sst'

aoa_values = np.arange(18) # starts from 0, does not include 18
# aoa_values = np.arange(-4, 6.01, 1) # starts from -4, does not include 6.01, step=1
lift_values = []

# Launch Fluent
solver = pyfluent.launch_fluent(
    mode = pyfluent.FluentMode.SOLVER, # MESHING, PURE_MESHING, SOLVER, SOLVER_ICING
    dimension = pyfluent.Dimension.THREE, # TWO, THREE
    precision = pyfluent.Precision.DOUBLE, # SINGLE, DOUBLE
    processor_count = 4,
    product_version = pyfluent.FluentVersion.v251,
    ui_mode = pyfluent.UIMode.NO_GUI # GUI, HIDDEN_GUI, NO_GRAPHICS, NO_GUI, NO_GUI_OR_GRAPHICS 
)

# Read case and data
solver.settings.file.read_case_data(file_name=f"S805_0deg_{model}.cas.h5")

# Loop for runs
for i in aoa_values:
  # Initialize
    solver.settings.solution.initialization.hybrid_initialize()
  # Solve
    solver.settings.solution.run_calculation.iterate(iter_count=500)
  # Get report definitions
    report = solver.settings.solution.report_definitions.compute(report_defs=['lift'])
    lift_values.append(report[0]['lift'][0])
  # Get residuals
    residual = solver.monitors.get_monitor_set_data(monitor_set_name='residual')
  # Get monitors
    monitor = solver.monitors.get_monitor_set_data(monitor_set_name='lift-rplot')
  # Plot monitors
    plt.figure(num=1, figsize=(12,8), dpi=100) # figure 1
    plt.cla() # clear
    plt.plot(monitor[0], monitor[1]['lift'])
    plt.xlabel('Iterations')
    plt.ylabel('Lift [N]')
    plt.savefig(f'{model}-lift-{i}deg.png')
  # Plot residual
    plt.figure(num=2, figsize=(12,8), dpi=100) # figure 2
    plt.cla() # clear
    plt.plot(residual[0], residual[1]['continuity'], label='continuity') 
    plt.plot(residual[0], residual[1]['x-velocity'], label='x-velocity') 
    plt.plot(residual[0], residual[1]['y-velocity'], label='y-velocity') 
    plt.plot(residual[0], residual[1]['z-velocity'], label='z-velocity') 
    plt.plot(residual[0], residual[1]['k'], label='k')
    plt.plot(residual[0], residual[1]['omega'], label='omega') # 'epsilon' for k-epsilon model
    plt.xlabel('Iterations')
    plt.yscale('log')
    plt.legend()
    plt.savefig(f'{model}-residual-{i}deg.png')
  # Rotate airfoil
    solver.settings.setup.mesh_interfaces.delete_all()
    solver.settings.mesh.modify_zones.rotate_zone(zone_names=['rotating'], rotation_angle=np.radians(-1), origin=[0.25,0,0], axis=[0,0,1])
    solver.settings.setup.mesh_interfaces.create_manually(name='intf', zone_list_1=['interface_s'], zone_list_2=['interface_r'])   

# Write the data to the CSV file
with open(f"{model}-forces.csv", mode='w', newline='') as file:
    writer = csv.writer(file)
    
    # Writing the header
    writer.writerow(["AoA (Degree)", "Lift Force (N)"])
    
    # Writing the data rows
    for aoa, lift in zip(aoa_values, lift_values):
        writer.writerow([aoa, lift])
solver.exit()
