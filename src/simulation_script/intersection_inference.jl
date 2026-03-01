#============================================================================================ 

A simulation script that runs different approaches in the traffic intersection example

Simulation videos are stored in the "data/" folder

============================================================================================#

function run_intersection_inference(; 
    number_trials = 5, solver = nothing, num_player = 2, ego_agent_id = 1,
    lane_id_per_player = [10, 13],
    ll = 2.0, lw = 0.45, turn_radius = 0.3, # lane length, width, turning radius
    collision_radius = 0.08, max_velocity = 0.2, max_acceleration = 0.12, max_ϕ = π/4,
    collision_avoidance_coefficient = 400, hard_constraints = true, # collision avoidance costs and inequalities (true needed for RACP)
    rng = Random.MersenneTwister(26), horizon = 15, n_sim_steps = 76,
    vector_size = 15, # number of position points that the ego keeps as observation
    turn_length = 1, # number of steps to take along the MPGP horizon
    max_grad_steps = 10, # max online gradient steps for MLE baseline
    lr = 2.1e-2, # step size for graident descent of MLE baseline
    root_folder = "data/",
    save = false,
    training_dataset_size = 700, #argument for loading training data set to get normalization factors
    episode_slicing_interval = 1,
    solver_string_lst = ["B-PinE", "B-MAP", "MARC-CVaR", "RACP", "DRCC", "DRCC-Chance"],
    save_video = true,
    cost_type = :original,      # :potential (Python-style) or :original (Julia-style)
    start_proximity = :normal,  # :normal (~0.85 apart), :close (~0.5), :very_close (~0.35)
    ego_start_proximity = nothing,      # override ego only, e.g. :far
    opponent_start_proximity = nothing,  # override opponent only, e.g. :close
    w_goal_running = 1.0,       # running goal cost weight (regularizes MCP for off-lane states)
    video_folder = nothing,     # override video save location, e.g. "data/simulations/far_start/"
    use_vae_goals = false,      # replace opponent goals with VAE prior samples (ensures goals are in VAE's learned range)
    drcc_chance_config_override = nothing,  # override DRCCChanceConfig, e.g. DRCCChanceConfig(; convergence_threshold=0.05)
    non_reactive_opponents = true,  # opponents follow pre-computed GT trajectory, ignoring ego
    custom_goal_overrides = nothing,  # Dict(player_id => [x, y]) to override specific player goals
    cvar_mcp_config_override = nothing,  # override CVaRMCPPlannerConfig, e.g. CVaRMCPPlannerConfig(; epsilon=0.05)
    drcc_goal_config_override = nothing,  # override DRCCGoalConfig, e.g. DRCCGoalConfig(; epsilon=0.05)
    nlp_config_override = nothing,        # override NLPPotentialConfig, e.g. NLPPotentialConfig(; epsilon=0.05)
)

    #=================================#
    # Construction of game objects
    #=================================#
    opponents_id = deleteat!(Vector(1:num_player), ego_agent_id)
    vertices, roadway = construct_intersection_roadway(; ll, lw, turn_radius)
    environment = RoadwayEnvironment(vertices, roadway, lane_id_per_player, collision_radius)
    game = construct_game(num_player; min_distance = 2 * collision_radius, hard_constraints,
        collision_avoidance_coefficient, environment, max_velocity, max_acceleration, max_ϕ, game_type = "intersection",
        cost_type, horizon, w_goal_running)
    # jldsave(root_folder*"game.jld2"; game)
    initial_state_set, goal_dataset, target_lane_distribution_opp = construct_intersection_dataset(game, horizon,
        rng, num_player, ego_agent_id, collision_radius, number_trials; max_velocity, vertices, start_proximity,
        ego_start_proximity, opponent_start_proximity)
    initial_state = initial_state_set[1]
    system_state = initial_state
    # get dimensions and index sets
    state_dimension = state_dim(game.dynamics.subsystems[1])
    control_dimension = control_dim(game.dynamics.subsystems[1])
    ego_state_idx = let
        offset = ego_agent_id != 1 ? sum([blocksizes(initial_state)[1][ii] for ii in 1:(ego_agent_id - 1)]) : 0
        Vector((offset + 1):(offset + blocksizes(initial_state)[1][ego_agent_id]))
    end
    solver = @something(solver, MCPCoupledOptimizationSolver(game, horizon, blocksizes(goal_dataset[1], 1))) # public solver for the uncontrolled agents
    mcp_game = solver.mcp_game

    #====================================#
    # Initialization of the solvers
    #====================================#
    observation_idx_set = construct_observation_index_set(;
        num_player, ego_agent_id, vector_size, state_dimension, mcp_game,
    )
    block_sizes_params = blocksizes(goal_dataset[1]) |> only
    # B-PinE
    vae, set_up = load_vae(; root_folder, dataset_size = training_dataset_size, episode_slicing_interval,
        num_player, lane_id_per_player)
    # Replace opponent goals with VAE prior samples to ensure goals match VAE's learned distribution
    if use_vae_goals
        num_opponents = num_player - 1
        θ_samples = sample_latent_space(vae; rng, num_samples = length(goal_dataset))
        for trial in 1:length(goal_dataset)
            old_goal = goal_dataset[trial]
            new_blocks = [old_goal[Block(1)]]  # keep ego goal
            for opp_idx in 1:num_opponents
                push!(new_blocks, θ_samples[(opp_idx-1)*2+1:opp_idx*2, trial])
            end
            goal_dataset[trial] = mortar(new_blocks)
        end
        println("Replaced opponent goals with VAE prior samples")
    end
    # Apply custom goal overrides (takes final precedence over dataset and VAE goals)
    if !isnothing(custom_goal_overrides)
        for trial in 1:length(goal_dataset)
            old_goal = goal_dataset[trial]
            new_blocks = [old_goal[Block(pid)] for pid in 1:num_player]
            for (pid, goal_xy) in custom_goal_overrides
                new_blocks[pid] = goal_xy
            end
            goal_dataset[trial] = mortar(new_blocks)
        end
        println("Applied custom goal overrides: $custom_goal_overrides")
    end
    if any(s -> s in CONTINGENCY_PLANNERS, solver_string_lst)
        # Compile CVaR constraints into MCP if CVaR-MCP planner is requested
        needs_cvar_mcp = "CVaR-MCP" in solver_string_lst || "DRCC-Goal" in solver_string_lst
        solver_config_kwargs = (;
            branching_time_configuration = ContingencyGames.Solver.StaticBranchingTime(horizon),
        )
        if needs_cvar_mcp
            solver_config_kwargs = (;
                solver_config_kwargs...,
                cvar_config = ContingencyGames.Solver.CVaRMCPConfig(true, 0.1, collision_radius, true),
            )
        end
        contingency_game_solver, contingency_game, initial_belief = setup_contingency_game_solver(;
            game,
            initial_state,
            ground_truth_parameters = goal_dataset[1],
            horizon,
            solver_configuration_kwargs = solver_config_kwargs,
        )
        number_of_hypotheses = contingency_game_solver.fields.number_of_hypotheses
    end
    # Risk-aware planner configs
    marc_config = MARCCVaRConfig(; num_bilevel_iterations=3)
    racp_config = RACPConfig(; ego_constraint_premultiplier=1.5, use_worst_case_focus=true, worst_case_weight_floor=0.2)
    drcc_config = DRCCConfig(; epsilon=0.1, scaling_factor=2.0, max_premultiplier=3.0,
        use_worst_case_focus=true, worst_case_weight_floor=0.2, collision_radius=collision_radius)
    drcc_chance_config = if !isnothing(drcc_chance_config_override)
        drcc_chance_config_override
    else
        DRCCChanceConfig(; epsilon=0.1, collision_radius=collision_radius,
            max_outer_iterations=5, initial_premultiplier=1.0, premultiplier_step=0.5,
            max_premultiplier=3.0, use_worst_case_focus=true, worst_case_weight_floor=0.2)
    end
    cvar_mcp_config = if !isnothing(cvar_mcp_config_override)
        cvar_mcp_config_override
    else
        CVaRMCPPlannerConfig(; epsilon=0.1, collision_radius=collision_radius,
            use_worst_case_focus=true, worst_case_weight_floor=0.2)
    end
    drcc_goal_config = if !isnothing(drcc_goal_config_override)
        drcc_goal_config_override
    else
        DRCCGoalConfig(; epsilon=0.1, collision_radius=collision_radius,
            scaling_factor=2.0, max_premultiplier=3.0,
            use_worst_case_focus=true, worst_case_weight_floor=0.2)
    end
    nlp_config = if !isnothing(nlp_config_override)
        nlp_config_override
    else
        NLPPotentialConfig(; epsilon=0.1, collision_radius=collision_radius,
            enable_ellipsoid=false, enable_cvar=false,
            use_worst_case_focus=true, worst_case_weight_floor=0.2)
    end
    # Setup NLP solvers if needed
    needs_nlp = any(s -> s in ["NLP-Potential", "NLP-Ellipsoid", "NLP-CVaR"], solver_string_lst)
    initial_belief_for_nlp = if needs_nlp
        [
            (; weight = 1.0 / number_of_hypotheses, state = initial_state,
               cost_parameters = goal_dataset[1],
               dynamics_parameters = nothing)
            for _ in 1:number_of_hypotheses
        ]
    else
        nothing
    end
    nlp_common_kwargs = if needs_nlp
        (;
            w_goal = 100.0, w_goal_running = w_goal_running,
            w_control_acc = 1.0, w_control_omega = 1.0,
            w_collision = Float64(collision_avoidance_coefficient),
            collision_radius = collision_radius,
            hard_collision_radius = 2 * collision_radius,
            max_velocity = max_velocity,
            max_acceleration = max_acceleration,
            max_steering = max_ϕ,
            ipopt_max_iter = 300, ipopt_tol = 1e-4, ipopt_print_level = 0,
        )
    else
        nothing
    end
    nlp_potential_solver = if "NLP-Potential" in solver_string_lst
        ContingencyGames.Solver.NLPContingencySolver(
            contingency_game, initial_belief_for_nlp;
            nlp_common_kwargs...,
            enable_ellipsoid = false,
        )
    else
        nothing
    end
    nlp_ellipsoid_solver = if "NLP-Ellipsoid" in solver_string_lst
        ContingencyGames.Solver.NLPContingencySolver(
            contingency_game, initial_belief_for_nlp;
            nlp_common_kwargs...,
            enable_ellipsoid = true,
            ellipsoid_epsilon = nlp_config.epsilon,
            ellipsoid_collision_offset = nlp_config.collision_radius,
        )
    else
        nothing
    end
    nlp_cvar_solver = if "NLP-CVaR" in solver_string_lst
        ContingencyGames.Solver.NLPContingencySolver(
            contingency_game, initial_belief_for_nlp;
            nlp_common_kwargs...,
            enable_cvar = true,
            cvar_epsilon = nlp_config.epsilon,
            cvar_collision_radius = nlp_config.collision_radius,
        )
    else
        nothing
    end
    nlp_ellipsoid_config = NLPPotentialConfig(; epsilon=nlp_config.epsilon, collision_radius=nlp_config.collision_radius,
        enable_ellipsoid=true, use_worst_case_focus=nlp_config.use_worst_case_focus,
        worst_case_weight_floor=nlp_config.worst_case_weight_floor)
    nlp_cvar_config = NLPPotentialConfig(; epsilon=nlp_config.epsilon, collision_radius=nlp_config.collision_radius,
        enable_cvar=true, use_worst_case_focus=nlp_config.use_worst_case_focus,
        worst_case_weight_floor=nlp_config.worst_case_weight_floor)
    # strategy of the ego agent
    receding_horizon_strategy_ego =
        WarmStartRecedingHorizonStrategy(; solver, game, turn_length, context_state = nothing)
    # store results
    result_data = initialize_result_data(; solver_string_lst)

    #==========================#
    # Begin of experiment loop
    #==========================#
    for solver_string in solver_string_lst
        for trial in 1:length(goal_dataset)
            println("#########################\n New Iteration: ", trial, "/", length(goal_dataset), "\n#########################")
            # initialization
            episode_data = initialize_episode_data()
            initial_state = initial_state_set[trial]
            system_state = initial_state
            goal_estimation = nothing
            goal = goal_dataset[trial]

            # strategy of the opponet
            receding_horizon_strategy =
                WarmStartRecedingHorizonStrategy(; solver, game, turn_length, context_state = goal)
            # initial solve for plotting
            strategy = MCPGameSolver.solve_trajectory_game!(receding_horizon_strategy.solver, game, system_state,
                receding_horizon_strategy; receding_horizon_strategy.solve_kwargs...)
            # Pre-compute opponent trajectory for non-reactive mode
            precomputed_opponent_states = if non_reactive_opponents
                println("Pre-computing non-reactive opponent trajectory...")
                temp_state = deepcopy(initial_state)
                temp_rhs = WarmStartRecedingHorizonStrategy(; solver, game, turn_length, context_state = goal)
                opp_states = [deepcopy(temp_state)]
                for _ in 1:n_sim_steps
                    temp_strat = solve_game_with_resolve!(temp_rhs, game, temp_state)
                    temp_traj, _, _ = rollout(game.dynamics, temp_strat, temp_state, horizon)
                    temp_state = temp_traj[turn_length + 1]
                    push!(opp_states, deepcopy(temp_state))
                end
                opp_states
            else
                nothing
            end
            # strategy.substrategies[ego_agent_id] = dummy_substrategy
            figure = Makie.Figure(resolution = (1200, 900))
            visualization = visualize!(figure, game, system_state, strategy; targets = goal, obstacle_radius = collision_radius,
                ego_agent_id, opponents_id)
            extra_viz = ExtraVisualization(nothing, nothing, nothing)
            if solver_string in CONTINGENCY_PLANNERS
                initial_belief = prior_belief_from_vae(vae; number_of_hypotheses, system_state, ll, lw, rng, visualization, extra_viz)
                contingency_solution = solve_contingency_game(contingency_game_solver, contingency_game, initial_belief)
                predicted_opponents_strategy = [deepcopy(contingency_solution.strategy.substrategies[oid]) for oid in opponents_id]
                predicted_opponents_trajectory = reduce(vcat, [s.fields.branch_strategies for s in predicted_opponents_strategy])
            else
                predicted_opponents_strategy = deepcopy(strategy.substrategies[opponents_id])
            end
            display(figure)
            predicted_strategy_visualization = visualize_prediction(predicted_opponents_strategy; visualization, ego_agent_id, rng)

            xs_observation = solver_string in CONTINGENCY_PLANNERS ? Array{Any}[] : Array{Float64}[]
            xs_pre = BlockArrays.BlockVector{Float64}[] # keep track of initial states for each inverse game solving
            last_solution = nothing # for warm-starting
            erase_last_solution!(receding_horizon_strategy)
            erase_last_solution!(receding_horizon_strategy_ego)

            # Start of the simulation loop
            sim_subdir = cost_type == :potential ? "simulations/potential_function/" : "simulations/"
            vid_base = isnothing(video_folder) ? root_folder * sim_subdir : video_folder
            video_path = vid_base * solver_string * "sim_steps" * string(trial) * ".mp4"
            record_or_loop = if save_video
                mkpath(vid_base)
                cb -> Makie.record(cb, figure, video_path, 1:n_sim_steps; framerate = 15)
            else
                cb -> for t in 1:n_sim_steps; cb(t); end
            end
            record_or_loop() do t
                # opponents' solve (use pre-computed state for non-reactive mode so opponents ignore ego)
                opponents_solve_state = if non_reactive_opponents && !isnothing(precomputed_opponent_states)
                    precomputed_opponent_states[t]
                else
                    system_state
                end
                time_exec_opponents = @elapsed strategy = solve_game_with_resolve!(receding_horizon_strategy, game, opponents_solve_state)
                #===========================================================#
                # player 2 infers player 1's objective and plans its motion
                if t-1 < vector_size && solver_string != "GT"
                    if solver_string in CONTINGENCY_PLANNERS
                        # Early phase: all contingency planners use prior belief + standard solve
                        time_exec = @elapsed initial_belief = prior_belief_from_vae(vae; number_of_hypotheses, system_state, ll, lw, rng, visualization, extra_viz)
                        contingency_solution = solve_contingency_game_with_warm_start(; contingency_game_solver, contingency_game, initial_belief, last_solution)
                        last_solution = contingency_solution.info.raw_solution
                        strategy_ego = contingency_solution.strategy.substrategies[ego_agent_id].fields.branch_strategies[1]
                        apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
                        predicted_opponents_trajectory = reduce(vcat, [deepcopy(contingency_solution.strategy.substrategies[oid].fields.branch_strategies) for oid in opponents_id])
                        solving_status = PATHSolver.MCP_Solved
                    end
                else
                    #=================================#                   
                    if solver_string == "B-PinE"
                        time_exec = @elapsed initial_belief = posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, ll, lw, rng, xs_observation, visualization, extra_viz)
                            contingency_solution = solve_contingency_game_with_warm_start(; contingency_game_solver, contingency_game, initial_belief, last_solution)
                        contingency_solved = contingency_solution.info.raw_solution.status == PATHSolver.MCP_Solved
                        last_solution = contingency_solved ? contingency_solution.info.raw_solution : nothing
                        if contingency_solved
                    strategy_ego = contingency_solution.strategy.substrategies[ego_agent_id].fields.branch_strategies[1]
                    apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
                        else
                            @info "Contingency game not solved cleanly, emergency braking..."
                            apply_braking!(; strategy, game, system_state, ego_agent_id, horizon, max_acceleration, rng)
                        end
                    predicted_opponents_trajectory = reduce(vcat, [deepcopy(contingency_solution.strategy.substrategies[oid].fields.branch_strategies) for oid in opponents_id])
                    #=================================#
                    elseif solver_string == "MARC-CVaR"
                        time_exec = @elapsed begin
                            initial_belief = posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, ll, lw, rng, xs_observation, visualization, extra_viz)
                            marc_result = solve_marc_cvar(;
                                contingency_game_solver, contingency_game,
                                belief = initial_belief, marc_config,
                                last_solution = last_solution,
                                ego_agent_id,
                            )
                            contingency_solution = marc_result.contingency_solution
                        end
                        contingency_solved = contingency_solution.info.raw_solution.status == PATHSolver.MCP_Solved
                        last_solution = contingency_solved ? contingency_solution.info.raw_solution : nothing
                        if contingency_solved
                            strategy_ego = contingency_solution.strategy.substrategies[ego_agent_id].fields.branch_strategies[1]
                            apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
                        else
                            @info "MARC-CVaR: contingency game not solved cleanly, emergency braking..."
                            apply_braking!(; strategy, game, system_state, ego_agent_id, horizon, max_acceleration, rng)
                        end
                        predicted_opponents_trajectory = reduce(vcat, [deepcopy(contingency_solution.strategy.substrategies[oid].fields.branch_strategies) for oid in opponents_id])
                        println("MARC-CVaR risk_weights: ", marc_result.risk_weights, " (", time_exec, "s)")
                    #=================================#
                    elseif solver_string == "RACP"
                        time_exec = @elapsed begin
                            initial_belief = posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, ll, lw, rng, xs_observation, visualization, extra_viz)
                            racp_result = solve_racp(;
                                contingency_game_solver, contingency_game,
                                belief = initial_belief, racp_config,
                                last_solution = last_solution,
                                ego_agent_id, num_player,
                            )
                            contingency_solution = racp_result.contingency_solution
                        end
                        contingency_solved = contingency_solution.info.raw_solution.status == PATHSolver.MCP_Solved
                        last_solution = contingency_solved ? contingency_solution.info.raw_solution : nothing
                        if contingency_solved
                            strategy_ego = contingency_solution.strategy.substrategies[ego_agent_id].fields.branch_strategies[1]
                            apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
                        else
                            @info "RACP: contingency game not solved cleanly, emergency braking..."
                            apply_braking!(; strategy, game, system_state, ego_agent_id, horizon, max_acceleration, rng)
                        end
                        predicted_opponents_trajectory = reduce(vcat, [deepcopy(contingency_solution.strategy.substrategies[oid].fields.branch_strategies) for oid in opponents_id])
                        println("RACP (", time_exec, "s)")
                    #=================================#
                    elseif solver_string == "DRCC"
                        time_exec = @elapsed begin
                            initial_belief = posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, ll, lw, rng, xs_observation, visualization, extra_viz)
                            drcc_result = solve_drcc(;
                                contingency_game_solver, contingency_game,
                                belief = initial_belief, drcc_config,
                                system_state,
                                last_solution = last_solution,
                                ego_agent_id, num_player,
                            )
                            contingency_solution = drcc_result.contingency_solution
                        end
                        contingency_solved = contingency_solution.info.raw_solution.status == PATHSolver.MCP_Solved
                        last_solution = contingency_solved ? contingency_solution.info.raw_solution : nothing
                        if contingency_solved
                            strategy_ego = contingency_solution.strategy.substrategies[ego_agent_id].fields.branch_strategies[1]
                            apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
                        else
                            @info "DRCC: contingency game not solved cleanly, emergency braking..."
                            apply_braking!(; strategy, game, system_state, ego_agent_id, horizon, max_acceleration, rng)
                        end
                        predicted_opponents_trajectory = reduce(vcat, [deepcopy(contingency_solution.strategy.substrategies[oid].fields.branch_strategies) for oid in opponents_id])
                        println("DRCC γ=", round(drcc_result.adaptive_premultiplier, digits=3),
                                " CVaR=", round(drcc_result.max_cvar_metric, digits=3), " (", time_exec, "s)")
                    #=================================#
                    elseif solver_string == "DRCC-Chance"
                        time_exec = @elapsed begin
                            initial_belief = posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, ll, lw, rng, xs_observation, visualization, extra_viz)
                            drcc_chance_result = solve_drcc_chance(;
                                contingency_game_solver, contingency_game,
                                belief = initial_belief, drcc_chance_config,
                                last_solution = last_solution,
                                ego_agent_id, num_player,
                            )
                            contingency_solution = drcc_chance_result.contingency_solution
                        end
                        contingency_solved = contingency_solution.info.raw_solution.status == PATHSolver.MCP_Solved
                        last_solution = contingency_solved ? contingency_solution.info.raw_solution : nothing
                        if contingency_solved
                            strategy_ego = contingency_solution.strategy.substrategies[ego_agent_id].fields.branch_strategies[1]
                            apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
                        else
                            @info "DRCC-Chance: contingency game not solved cleanly, emergency braking..."
                            apply_braking!(; strategy, game, system_state, ego_agent_id, horizon, max_acceleration, rng)
                        end
                        predicted_opponents_trajectory = reduce(vcat, [deepcopy(contingency_solution.strategy.substrategies[oid].fields.branch_strategies) for oid in opponents_id])
                        println("DRCC-Chance γ=", round(drcc_chance_result.adaptive_premultiplier, digits=3),
                                " CVaR=", round(drcc_chance_result.max_cvar_metric, digits=3),
                                " iters=", length(drcc_chance_result.iteration_history),
                                " conv=", drcc_chance_result.converged, " (", time_exec, "s)")
                    #=================================#
                    elseif solver_string == "CVaR-MCP"
                        time_exec = @elapsed begin
                            initial_belief = posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, ll, lw, rng, xs_observation, visualization, extra_viz)
                            cvar_mcp_result = solve_cvar_mcp(;
                                contingency_game_solver, contingency_game,
                                belief = initial_belief, cvar_mcp_config,
                                last_solution = last_solution,
                                ego_agent_id, num_player,
                            )
                            contingency_solution = cvar_mcp_result.contingency_solution
                        end
                        contingency_solved = contingency_solution.info.raw_solution.status == PATHSolver.MCP_Solved
                        last_solution = contingency_solved ? contingency_solution.info.raw_solution : nothing
                        if contingency_solved
                            strategy_ego = contingency_solution.strategy.substrategies[ego_agent_id].fields.branch_strategies[1]
                            apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
                        else
                            @info "CVaR-MCP: contingency game not solved cleanly, emergency braking..."
                            apply_braking!(; strategy, game, system_state, ego_agent_id, horizon, max_acceleration, rng)
                        end
                        predicted_opponents_trajectory = reduce(vcat, [deepcopy(contingency_solution.strategy.substrategies[oid].fields.branch_strategies) for oid in opponents_id])
                        println("CVaR-MCP solved=", cvar_mcp_result.solved, " (", time_exec, "s)")
                    #=================================#
                    elseif solver_string == "DRCC-Goal"
                        time_exec = @elapsed begin
                            initial_belief = posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, ll, lw, rng, xs_observation, visualization, extra_viz)
                            drcc_goal_result = solve_drcc_goal(;
                                contingency_game_solver, contingency_game,
                                belief = initial_belief, drcc_goal_config,
                                system_state,
                                last_solution = last_solution,
                                ego_agent_id, num_player,
                            )
                            contingency_solution = drcc_goal_result.contingency_solution
                        end
                        contingency_solved = contingency_solution.info.raw_solution.status == PATHSolver.MCP_Solved
                        last_solution = contingency_solved ? contingency_solution.info.raw_solution : nothing
                        if contingency_solved
                            strategy_ego = contingency_solution.strategy.substrategies[ego_agent_id].fields.branch_strategies[1]
                            apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
                        else
                            @info "DRCC-Goal: contingency game not solved cleanly, emergency braking..."
                            apply_braking!(; strategy, game, system_state, ego_agent_id, horizon, max_acceleration, rng)
                        end
                        predicted_opponents_trajectory = reduce(vcat, [deepcopy(contingency_solution.strategy.substrategies[oid].fields.branch_strategies) for oid in opponents_id])
                        println("DRCC-Goal γ=", round(drcc_goal_result.adaptive_premultiplier, digits=3),
                                " CVaR=", round(drcc_goal_result.max_cvar_metric, digits=3),
                                " solved=", drcc_goal_result.solved, " (", time_exec, "s)")
                    #=================================#
                    elseif solver_string == "NLP-Potential"
                        time_exec = @elapsed begin
                            initial_belief = posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, ll, lw, rng, xs_observation, visualization, extra_viz)
                            nlp_result = solve_nlp_potential(;
                                nlp_solver = nlp_potential_solver,
                                contingency_game, belief = initial_belief,
                                nlp_config, system_state,
                                ego_agent_id, num_player,
                            )
                            contingency_solution = nlp_result.contingency_solution
                        end
                        contingency_solved = nlp_result.solved
                        if contingency_solved
                            strategy_ego = contingency_solution.strategy.substrategies[ego_agent_id].fields.branch_strategies[1]
                            apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
                        else
                            @info "NLP-Potential: solver did not converge, emergency braking..."
                            apply_braking!(; strategy, game, system_state, ego_agent_id, horizon, max_acceleration, rng)
                        end
                        predicted_opponents_trajectory = reduce(vcat, [deepcopy(contingency_solution.strategy.substrategies[oid].fields.branch_strategies) for oid in opponents_id])
                        println("NLP-Potential solved=", nlp_result.solved,
                                " status=", nlp_result.contingency_solution.info.ipopt_status,
                                " CVaR=", round(nlp_result.max_cvar_metric, digits=3), " (", time_exec, "s)")
                    #=================================#
                    elseif solver_string == "NLP-Ellipsoid"
                        time_exec = @elapsed begin
                            initial_belief = posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, ll, lw, rng, xs_observation, visualization, extra_viz)
                            nlp_result = solve_nlp_potential(;
                                nlp_solver = nlp_ellipsoid_solver,
                                contingency_game, belief = initial_belief,
                                nlp_config = nlp_ellipsoid_config, system_state,
                                ego_agent_id, num_player,
                            )
                            contingency_solution = nlp_result.contingency_solution
                        end
                        contingency_solved = nlp_result.solved
                        if contingency_solved
                            strategy_ego = contingency_solution.strategy.substrategies[ego_agent_id].fields.branch_strategies[1]
                            apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
                        else
                            @info "NLP-Ellipsoid: solver did not converge, emergency braking..."
                            apply_braking!(; strategy, game, system_state, ego_agent_id, horizon, max_acceleration, rng)
                        end
                        predicted_opponents_trajectory = reduce(vcat, [deepcopy(contingency_solution.strategy.substrategies[oid].fields.branch_strategies) for oid in opponents_id])
                        println("NLP-Ellipsoid solved=", nlp_result.solved,
                                " status=", nlp_result.contingency_solution.info.ipopt_status,
                                " CVaR=", round(nlp_result.max_cvar_metric, digits=3), " (", time_exec, "s)")
                    #=================================#
                    elseif solver_string == "NLP-CVaR"
                        time_exec = @elapsed begin
                            initial_belief = posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, ll, lw, rng, xs_observation, visualization, extra_viz)
                            nlp_result = solve_nlp_potential(;
                                nlp_solver = nlp_cvar_solver,
                                contingency_game, belief = initial_belief,
                                nlp_config = nlp_cvar_config, system_state,
                                ego_agent_id, num_player,
                            )
                            contingency_solution = nlp_result.contingency_solution
                        end
                        contingency_solved = nlp_result.solved
                        if contingency_solved
                            strategy_ego = contingency_solution.strategy.substrategies[ego_agent_id].fields.branch_strategies[1]
                            apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
                        else
                            @info "NLP-CVaR: solver did not converge, emergency braking..."
                            apply_braking!(; strategy, game, system_state, ego_agent_id, horizon, max_acceleration, rng)
                        end
                        predicted_opponents_trajectory = reduce(vcat, [deepcopy(contingency_solution.strategy.substrategies[oid].fields.branch_strategies) for oid in opponents_id])
                        println("NLP-CVaR solved=", nlp_result.solved,
                                " status=", nlp_result.contingency_solution.info.ipopt_status,
                                " CVaR=", round(nlp_result.max_cvar_metric, digits=3), " (", time_exec, "s)")
                    #=================================#
                    elseif solver_string == "B-MAP"
                        information_vector = reduce(vcat, xs_observation)
                        reduced_observation = extract_observation(xs_observation; ego_agent_id, num_player, observation_dim = 3)
                        time_exec = @elapsed goal_estimation = sample_goal_from_vae_posterior(vae; set_up, system_state, ll, lw, rng, xs_observation = reduced_observation, visualization)
                        visualize_mle_estimates!(visualization.environment_axis, goal_estimation; t, n_sim_steps)
                        receding_horizon_strategy_ego.context_state = goal_estimation
                        # solve forward game
                        time_forward = @elapsed strategy_ego = solve_game_with_resolve!(receding_horizon_strategy_ego, game, system_state)
                        time_exec += time_forward
                        println(time_exec, "s")
                        solving_status = check_solver_status!(
                            receding_horizon_strategy_ego, strategy, strategy_ego, game, system_state, 
                            ego_agent_id, horizon, max_acceleration, rng
                        )
                        predicted_opponents_trajectory = strategy_ego.substrategies[opponents_id]
                    #=================================#
                    elseif solver_string in ["R-MLE", "BP-MLE"]
                        information_vector = reduce(vcat, xs_observation)
                        #=================================# # liu2023ral (enhanced with vae prior)
                        # very first initialization (later use the previous estimation as warm start)
                        if solver_string == "R-MLE"
                            random_goal = sample_random_initial_guess(; rng, lw, collision_radius, ego_agent_id, goal, num_player)# 
                            initial_estimation = !isnothing(goal_estimation) ? goal_estimation : random_goal
                        elseif solver_string == "BP-MLE"
                            initial_estimation = !isnothing(goal_estimation) ? goal_estimation : sample_goal_from_vae_prior(vae; system_state, num_player, ll, lw, 
                                ego_agent_id, ego_ego = goal[Block(ego_agent_id)], rng, visualization)
                        end
                        # solve inverse game
                        goal_estimation, last_solution, i_, info_, time_exec = interactive_inference_by_backprop(mcp_game, xs_pre[1],
                            information_vector, initial_estimation, goal[Block(ego_agent_id)]; max_grad_steps, lr, 
                            last_solution = last_solution, num_player, ego_agent_id, observation_idx_set, ego_state_idx,
                            lw, collision_radius, visualization,
                        )
                        visualize_mle_estimates!(visualization.environment_axis, goal_estimation; t, n_sim_steps)
                        receding_horizon_strategy_ego.context_state = goal_estimation
                        # solve forward game
                        time_forward = @elapsed strategy_ego = solve_game_with_resolve!(receding_horizon_strategy_ego, game, system_state)
                        time_exec += time_forward
                        println(time_exec, "s")
                        solving_status = check_solver_status!(
                            receding_horizon_strategy_ego, strategy, strategy_ego, game, system_state, 
                            ego_agent_id, horizon, max_acceleration, rng
                        )
                        predicted_opponents_trajectory = strategy_ego.substrategies[opponents_id]
                        #=================================#
                        #=================================#
                    elseif solver_string == "St-BP"
                        if t-1 == vector_size
                            # randomly sampling from the VAE prior as a heuristic estimation of the opoonent's goal
                            time_exec = @elapsed goal_estimation = sample_goal_from_vae_prior(vae; system_state, num_player, ll, lw, 
                                ego_agent_id, ego_ego = goal[Block(ego_agent_id)], rng, visualization)
                        receding_horizon_strategy_ego.context_state = goal_estimation
                        end
                        # solve forward game
                        time_exec = @elapsed strategy_ego = solve_game_with_resolve!(receding_horizon_strategy_ego, game, system_state)
                        println(time_exec, "s")
                        solving_status = check_solver_status!(
                            receding_horizon_strategy_ego, strategy, strategy_ego, game, system_state, 
                            ego_agent_id, horizon, max_acceleration, rng
                        )
                        predicted_opponents_trajectory = strategy_ego.substrategies[opponents_id]     
                    elseif solver_string == "GT"
                        #=================================# # ground truth (game-theoretic interaction in a centralized fashion)
                        time_exec = time_exec_opponents
                        goal_estimation = goal
                        predicted_opponents_trajectory = strategy.substrategies[opponents_id]
                        #=================================#
                    else
                        error("Not a valid solver name!") 
                    end
                end
                #===========================================================#
                # visualize what the ego thinks the opponent will do
                let
                    if t-1 < vector_size && !(solver_string in CONTINGENCY_PLANNERS)
                        strategy_to_be_visualized = strategy.substrategies[opponents_id]
                    elseif t-1 >= vector_size && !(solver_string in CONTINGENCY_PLANNERS)
                        strategy_to_be_visualized = predicted_opponents_trajectory
                    else
                        strategy_to_be_visualized = predicted_opponents_trajectory
                    end
                    map(1:length(predicted_strategy_visualization)) do ii
                        if !(solver_string in CONTINGENCY_PLANNERS)
                            predicted_strategy_visualization[ii][] = strategy_to_be_visualized[ii]
                        else
                            predicted_strategy_visualization[ii][] = 
                                contingency2liftedstrategy(strategy_to_be_visualized[ii], ii, rng)
                        end
                    end
                end

                # update state
                pointmasses_trajectory, control_sequence, _ =
                    rollout(game.dynamics, strategy, system_state, horizon)
                system_state = pointmasses_trajectory[turn_length + 1]
                # Non-reactive opponents: override opponent positions with pre-computed GT trajectory
                if non_reactive_opponents && !isnothing(precomputed_opponent_states)
                    for oid in opponents_id
                        system_state[Block(oid)] .= precomputed_opponent_states[t + 1][Block(oid)]
                    end
                end
                previous_state = pointmasses_trajectory[turn_length]
                # update observation
                update_observation_vec!(; solver_string, xs_observation, xs_pre, system_state, num_player, ego_agent_id, previous_state, vector_size)
                # visualization
                visualization.strategy[] = strategy
                # visualization.targets[] = goal
                for (x, _) in zip(pointmasses_trajectory, 1)
                    visualization.pointmasses[] = x
                end
                if !isnothing(extra_viz.history)
                    extra_viz.history[] = episode_data.states[(end-vector_size+1):end]
                end
                if t == vector_size + 1 && isnothing(extra_viz.history)
                    extra_viz.history = Makie.Observable(episode_data.states[(end-vector_size+1):end])
                    visualize_history!(visualization.environment_axis, extra_viz.history)
                end
                # store data
                is_contingency = solver_string in CONTINGENCY_PLANNERS
                risk_weights_step = if t > vector_size && solver_string == "MARC-CVaR"
                    marc_result.risk_weights
                elseif t > vector_size && solver_string == "DRCC"
                    [drcc_result.adaptive_premultiplier, drcc_result.max_cvar_metric]
                elseif t > vector_size && solver_string == "DRCC-Chance"
                    [drcc_chance_result.adaptive_premultiplier, drcc_chance_result.max_cvar_metric]
                elseif t > vector_size && solver_string in ["NLP-Potential", "NLP-Ellipsoid"]
                    [nlp_result.max_cvar_metric]
                else
                    nothing
                end
                load_episode_data!(; episode_data, solver_string, system_state, control = control_sequence[1].reference_control,
                    goal, time_exec = t>vector_size ? time_exec : nothing,
                    goal_estimation = is_contingency ? nothing : goal_estimation,
                    predicted_opponents_trajectory = t>vector_size ? predicted_opponents_trajectory : nothing,
                    belief = is_contingency ? initial_belief : nothing,
                    solve_status = is_contingency ? contingency_solution.info.raw_solution.status : nothing,
                    risk_weights_step)                    
            end
            push!(result_data[solver_string], episode_data)
        end
        if save # save data
            # Save per-solver file (safe for parallel runs) + combined file
            results_subdir = cost_type == :potential ? "simulations/potential_function/" : ""
            mkpath(root_folder * results_subdir)
            jldsave(root_folder * results_subdir * "results_$(solver_string).jld2"; result_data)
            jldsave(root_folder * results_subdir * "monte_carlo_results.jld2"; result_data)
        end
    end
    result_data
end