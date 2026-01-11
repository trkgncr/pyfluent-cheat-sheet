# -*- coding: utf-8 -*-
"""
Created on Fri Nov 28 16:04:44 2025

@author: turkay.gencer
"""

import ansys.fluent.core as pyfluent
import matplotlib.pyplot as plt
import pandas as pd
import math
from timeit import default_timer as timer

# CONDITIONS FOR STANDARD ISA
T = 15 # Celsius
P = 101325 # Pa
R = 287.052874
density = P / (R * (T + 288.15)) # kg/m3
viscosity = 1.7894e-05 # kg/(m s)

gamma = 1.4
speed_of_sound = math.sqrt(gamma*R*(273.15+T))

# SIMULATIONS TO BE RUN
start_idx = 2 # included
end_idx = 101  # excluded
save_case = True
generate_mesh = True

# READ AND BACKUP CSV
wd = '\\database\\'
filename = 'munution-surface-r4.msh.h5'
try:
    df = pd.read_csv(f'{wd}database.csv', index_col='Analiz')
    df.to_csv(f'{wd}database_backup.csv', index=True)
except FileNotFoundError as e:
    print(f'ERROR: File not found! {e}')
except Exception as e:
    print(f'ERROR: {e}') 
    
pivot_flap = [880.1827, 75.1633, 0]
axis_flap1 = [0, 0, -1]
axis_flap2 = [0, 0, 1]

pivot_tail = [2125, 0, 0]
axis_tail1 = [0, -math.cos(math.radians(60)), -math.sin(math.radians(60))]
axis_tail2 = [0, -math.cos(math.radians(60)), math.sin(math.radians(60))]

# START LOOP
df_run = df.iloc[start_idx-1:end_idx-1].copy()
for idx, row in df_run.iterrows():
    mach = row['Mach']
    alfa = row['alfa']
    beta = row['beta']
    delta_e = row['delta_e']
    delta_r = row['delta_r']
    delta_a = row['delta_a']
    delta_f = row['delta_f']
    
    flap1_angle = delta_a + delta_f
    flap2_angle = delta_a - delta_f
    tail1_angle = delta_e - delta_r
    tail2_angle = -delta_e -delta_r
    
    if generate_mesh:    
        # LAUNCH FLUENT MESHING
        meshing = pyfluent.launch_fluent(
            mode=pyfluent.FluentMode.MESHING,
            precision=pyfluent.Precision.DOUBLE,
            processor_count=12,
            product_version = pyfluent.FluentVersion.v252,
            # ui_mode=pyfluent.UIMode.NO_GUI_OR_GRAPHICS,
            ui_mode=pyfluent.UIMode.GUI,
            cwd=wd
        )
    
        # READ SURFACE MESH
        meshing.tui.file.read_mesh(filename)
    
        # ROTATE FLAP 1
        meshing.tui.boundary.manage.rotate("flap1", #"flap1-te1", "flap1-te2", "flap1-te3",
                                           "()", flap1_angle, axis_flap1[0], axis_flap1[1], axis_flap1[2], "()", pivot_flap[0], pivot_flap[1], pivot_flap[2], "()", "no" )
    
        #ROTATE FLAP 2
        meshing.tui.boundary.manage.rotate("flap2", #"flap2-te1", "flap2-te2", "flap2-te3", 
                                           "()", flap2_angle, axis_flap2[0], axis_flap2[1], axis_flap2[2], "()", pivot_flap[0], pivot_flap[1], pivot_flap[2], "()", "no" )
    
        # ROTATE TAIL 1
        # meshing.tui.boundary.manage.rotate("tail1", "tail1-tip", "origin-tail1", "origin-tail1-tip", "origin-boi-tail1", "origin-boi-tail1-te", "()", tail1_angle, axis_tail1[0], axis_tail1[1], axis_tail1[2], "()", pivot_tail[0], pivot_tail[1], pivot_tail[2], "()", "no" )
        # meshing.tui.boundary.manage.rotate("tail1", "tail1-tip", "()", tail1_angle, axis_tail1[0], axis_tail1[1], axis_tail1[2], "()", pivot_tail[0], pivot_tail[1], pivot_tail[2], "()", "no" )
        meshing.tui.boundary.manage.rotate("tail1", "tail1-tip", "origin-tail1", "origin-tail1-tip", "origin-boi-tail1", "()", tail1_angle, axis_tail1[0], axis_tail1[1], axis_tail1[2], "()", pivot_tail[0], pivot_tail[1], pivot_tail[2], "()", "no" )
    
        #ROTATE TAIL 2
        # meshing.tui.boundary.manage.rotate("tail2", "tail2-tip", "origin-tail2", "origin-tail2-tip", "origin-boi-tail2", "origin-boi-tail2-te", "()", tail2_angle, axis_tail2[0], axis_tail2[1], axis_tail2[2], "()", pivot_tail[0], pivot_tail[1], pivot_tail[2], "()", "no" )
        # meshing.tui.boundary.manage.rotate("tail2", "tail2-tip", "()", tail2_angle, axis_tail2[0], axis_tail2[1], axis_tail2[2], "()", pivot_tail[0], pivot_tail[1], pivot_tail[2], "()", "no" )
        meshing.tui.boundary.manage.rotate("tail2", "tail2-tip", "origin-tail2", "origin-tail2-tip", "origin-boi-tail2", "()", tail2_angle, axis_tail2[0], axis_tail2[1], axis_tail2[2], "()", pivot_tail[0], pivot_tail[1], pivot_tail[2], "()", "no" )
    
        # COMPUTE SIZE FIELD
        meshing_start = timer()
        # meshing.tui.scoped_sizing.compute()
    
        # GENERATE VOLUME MESH
        # meshing.tui.mesh.tet.controls.cell_sizing("size-field")
        # meshing.tui.mesh.auto_mesh("munution", "no", "scoped", "pyramids", "tet", "yes")
        # meshing.tui.mesh.poly.controls.cell_sizing("size-field")
        # meshing.tui.mesh.auto_mesh("munution3", "no", "scoped", "pyramids", "poly", "yes")
        meshing.tui.mesh.auto_mesh("munution3", "no", "scoped", "pyramids", "poly-hexcore", "yes")
        
        # meshing.tui.boundary.manage.merge("wing1", "wing1-te1", "wing1-te2", "wing1-te3", "()", "first-zone")
        # meshing.tui.boundary.manage.merge("wing2", "wing2-te1", "wing2-te2", "wing2-te3", "()", "first-zone")
        # meshing.tui.boundary.manage.merge("flap1", "flap1-te1", "flap1-te2", "flap1-te3", "()", "first-zone")
        # meshing.tui.boundary.manage.merge("flap2", "flap2-te1", "flap2-te2", "flap2-te3", "()", "first-zone")
        meshing_end = timer()
        meshing_time = meshing_end - meshing_start
        df.loc[idx, 'meshing_time'] = meshing_time / 60
    
        try:
            df.to_csv(f'{wd}database.csv', index=True)
        except Exception as e:
            print(f'ERROR: {e}')
    
        # PREPARE FOR SOLVE
        meshing.tui.mesh.prepare_for_solve("yes")
    
        # WRITE MESH
        mesh_file = f"Analiz{idx}\\Analiz{idx}.msh.h5"
        meshing.tui.file.write_mesh(mesh_file)
    
        # # EXIT FLUENT MESHING
        meshing.exit()
        
    cwd = wd + f'Analiz{idx}\\'
    mesh_file = f"Analiz{idx}.msh.h5"

    # LAUNCH FLUENT SOLVER
    solver = pyfluent.launch_fluent(
        mode=pyfluent.FluentMode.SOLVER,
        precision=pyfluent.Precision.DOUBLE,
        processor_count=12,
        gpu=[0,1],
        product_version = pyfluent.FluentVersion.v252,
        # ui_mode=pyfluent.UIMode.NO_GUI_OR_GRAPHICS,
        ui_mode=pyfluent.UIMode.GUI,
        cwd=cwd
    )

    # READ MESH
    solver.settings.file.read_mesh(file_name=mesh_file)

    # CHANGE FLUID PROPERTIES
    # air = solver.settings.setup.materials.fluid["air"]
    # air.density = density
    # air.viscosity = viscosity
    # # air.thermal_conductivity = 0.026
    # # air.specific_heat = 1006.0

    # DEFINE BOUNDARY CONDITIONS
    velocity = mach*speed_of_sound
    inlet = solver.settings.setup.boundary_conditions.velocity_inlet["inlet"]
    inlet.momentum.velocity_specification_method = "Magnitude and Direction"
    inlet.momentum.velocity_magnitude = velocity
    inlet.momentum.flow_direction[0] = math.cos(math.radians(alfa))*math.cos(math.radians(beta)) # x-component of flow direction
    inlet.momentum.flow_direction[1] = math.sin(math.radians(alfa))*math.cos(math.radians(beta)) # y-component of flow direction
    inlet.momentum.flow_direction[2] = math.sin(math.radians(beta)) # z-component of flow direction
    inlet.turbulence.turbulent_intensity = 0.01
    inlet.turbulence.turbulent_viscosity_ratio = 1
    # inlet.thermal.temperature = T + 273.15  # Kelvin
    # inlet_state = inlet.get_state()

    # solver.settings.setup.general.operating_conditions.operating_pressure = P
    
    outlet = solver.settings.setup.boundary_conditions.pressure_outlet["outlet"]
    outlet.momentum.gauge_pressure = 0
    outlet.turbulence.backflow_turbulent_intensity = 0.01
    outlet.turbulence.backflow_turbulent_viscosity_ratio = 1
    # outlet.thermal.backflow_total_temperature = 293.15
    # outlet_state = outlet.get_state()

    # SOLUTION METHODS
    methods = solver.settings.solution.methods
    methods.p_v_coupling.flow_scheme = 'Coupled' # 'SIMPLE', 'SIMPLEC', 'PISO', 'Coupled'
    # methods.spatial_discretization.gradient_scheme = 'least-square-cell-based' # 'green-gauss-node-based', 'green-gauss-cell-based', 'least-square-cell-based'
    methods.pseudo_time_method.formulation.coupled_solver = 'global-time-step'
    methods.expert.first_to_second_order_blending = 1
    # methods_state = methods.get_state()
    
    # SOLUTION CONTROLS
    controls = solver.settings.solution.controls
    controls.p_v_controls.explicit_momentum_under_relaxation = 0.4
    controls.p_v_controls.explicit_pressure_under_relaxation = 0.4

    # REPORT DEFINITIONS
    rep_defs = pyfluent.solver.ReportDefinitions(settings_source=solver)
    force = rep_defs.force
    
    force["force_x"] = {}
    force["force_x"].per_selection = True
    force["force_x"].zones = ['*']
    force["force_x"].force_vector = [1, 0, 0]
    force["force_x"].create_report_plot = True
    force["force_x"].create_report_file = True
    
    force["force_y"] = {}
    force["force_y"].per_selection = True
    force["force_y"].zones = ['*']
    force["force_y"].force_vector = [0, 1, 0]
    force["force_y"].create_report_plot = True
    force["force_y"].create_report_file = True
    
    force["force_z"] = {}
    force["force_z"].per_selection = True
    force["force_z"].zones = ['*']
    force["force_z"].force_vector = [0, 0, 1]
    force["force_z"].create_report_plot = True
    force["force_z"].create_report_file = True
    
    moment = rep_defs.moment
    
    moment["moment_x"] = {}
    moment["moment_x"].per_selection = True
    moment["moment_x"].zones = ['*']
    moment["moment_x"].mom_axis = [1, 0, 0]
    moment["moment_x"].mom_center = [-0.08, 0.0, 0.0]
    moment["moment_x"].report_output_type = "Moment"
    moment["moment_x"].create_report_plot = True
    moment["moment_x"].create_report_file = True
    
    moment["moment_y"] = {}
    moment["moment_y"].per_selection = True
    moment["moment_y"].zones = ['*']
    moment["moment_y"].mom_axis = [0, 1, 0]
    moment["moment_y"].mom_center = [-0.08, 0.0, 0.0]
    moment["moment_y"].report_output_type = "Moment"
    moment["moment_y"].create_report_plot = True
    moment["moment_y"].create_report_file = True
    
    moment["moment_z"] = {}
    moment["moment_z"].per_selection = True
    moment["moment_z"].zones = ['*']
    moment["moment_z"].mom_axis = [0, 0, 1]
    moment["moment_z"].mom_center = [-0.08, 0.0, 0.0]
    moment["moment_z"].report_output_type = "Moment"
    moment["moment_z"].create_report_plot = True
    moment["moment_z"].create_report_file = True
    
    # moment_state = moment.get_state()
    # force_state = force.get_state()
    
    # INITIALIZE AND RUN
    solver_start = timer()
    solver.settings.solution.initialization.hybrid_initialize()
    pseudo_settings = solver.settings.solution.run_calculation.pseudo_time_settings.time_step_method
    pseudo_settings.time_step_size_scale_factor = 0.4
    iter_count = 100
    solver.settings.solution.run_calculation.iterate(iter_count=iter_count)
    solver_end = timer()
    solver_time = solver_end - solver_start
    
    residual = solver.monitors.get_monitor_set_data(monitor_set_name='residual')
    monitor_fx = solver.monitors.get_monitor_set_data(monitor_set_name='force_x-rplot')
    monitor_fy = solver.monitors.get_monitor_set_data(monitor_set_name='force_y-rplot')
    monitor_fz = solver.monitors.get_monitor_set_data(monitor_set_name='force_z-rplot')
    monitor_mx = solver.monitors.get_monitor_set_data(monitor_set_name='moment_x-rplot')
    monitor_my = solver.monitors.get_monitor_set_data(monitor_set_name='moment_y-rplot')
    monitor_mz = solver.monitors.get_monitor_set_data(monitor_set_name='moment_z-rplot')
    
    # Plot residual
    plt.figure(figsize=(12,8), dpi=100)
    plt.cla()
    plt.plot(residual[0], residual[1]['continuity'], label='continuity') 
    plt.plot(residual[0], residual[1]['x-velocity'], label='x-velocity') 
    plt.plot(residual[0], residual[1]['y-velocity'], label='y-velocity') 
    plt.plot(residual[0], residual[1]['z-velocity'], label='z-velocity') 
    plt.plot(residual[0], residual[1]['k'], label='k')
    plt.plot(residual[0], residual[1]['omega'], label='omega')
    plt.xlabel('Iterations')
    plt.yscale('log')
    plt.legend(loc='upper right')
    plt.savefig(f'{cwd}plot-residual.png')
    
    # Plot monitor
    monitors = {
        'Force-x [N]': monitor_fx,
        'Force-y [N]': monitor_fy,
        'Force-z [N]': monitor_fz,
        'Moment-x [N.m]': monitor_mx,
        'Moment-y [N.m]': monitor_my,
        'Moment-z [N.m]': monitor_mz,
    }
    plt.figure(figsize=(12,8), dpi=100)
    plt.cla()
    for monitor_name, monitor_data in monitors.items():
        x_iter = monitor_data[0]
        plt.cla()
        for y_key, y_values in monitor_data[1].items():
            y_label = y_key.split('(')[1].rstrip(')')
            plt.plot(x_iter[20:], y_values[20:], label=y_label)
        plt.legend(loc='upper right', ncol=2)
        plt.xlabel('Iterations')
        plt.ylabel(monitor_name)
        save_name = monitor_name.split(' ')[0].lower()
        plt.savefig(f'{cwd}plot-{save_name}.png')
    
    # COMPUTE REPORTS
    report = solver.settings.solution.report_definitions.compute(
        report_defs=['force_x', 'force_y', 'force_z', 
                     'moment_x', 'moment_y', 'moment_z'])
    
    # FORCES AND MOMENTS
    magnitude_map = {
        'fx': {'i': 0, 'type': 'force', 'axis': 'x'},
        'fy': {'i': 1, 'type': 'force', 'axis': 'y'},
        'fz': {'i': 2, 'type': 'force', 'axis': 'z'},
        'mx': {'i': 3, 'type': 'moment', 'axis': 'x'},
        'my': {'i': 4, 'type': 'moment', 'axis': 'y'},
        'mz': {'i': 5, 'type': 'moment', 'axis': 'z'}
    }

    components = {
        'total': [''],
        'wing1': ['wing1', 'wing1-tip', 'wing1-inner'],
        'wing2': ['wing2', 'wing2-tip', 'wing2-inner'],
        'flap1': ['flap1'],
        'flap2': ['flap2'],
        'tail1': ['tail1', 'tail1-tip'],
        'tail2': ['tail2', 'tail2-tip'],
        'burun': ['burun'],
        'govde': ['govde'],
        'kuyruk': ['kuyruk']
    }

    results = {}

    for output_name, props in magnitude_map.items():      
        i = props['i']
        type_ = props['type']
        axis = props['axis']
        
        for part_group, part_list in components.items():
            output_var_name = f'{output_name}_{part_group}' 
            total_value = 0.0
            
            for component_part in part_list:
                key_string = f'{type_}_{axis}' if part_group == 'total' else f'{type_}_{axis}({component_part})'
                total_value += report[i][key_string][0]
            
            results[output_var_name] = total_value
    
    # UPDATE CSV
    df.loc[idx, 'converged'] = 1 if residual[0][-1] < iter_count else 0
    df.loc[idx, 'solver_time'] = solver_time / 60
    
    for column_name, column_value in results.items():
        df.loc[idx, column_name] = column_value
    
    try:
        df.to_csv(f'{wd}database.csv', index=True)
    except Exception as e:
        print(f'ERROR: {e}')
    
    # SAVE CASE AND DATA
    if save_case:
        solver.settings.file.write(file_type="case-data", file_name=f"Analiz{idx}.cas.h5")

    # EXIT SOLVER
    solver.exit()
    
print('\n___PROCESS COMPLETED___')
