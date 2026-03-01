#===========================================

This file contains general utility functions

============================================#


#======== environment =========#

struct RoadwayEnvironment{T}
    set::T
    roadway::Roadway
    lane_id_per_player::Vector
    radius::Float64
end

function RoadwayEnvironment(vertices::AbstractVector{<:AbstractVector{<:Real}}, roadway::Roadway, 
        lane_id_per_player::Vector, radius::Float64)
    RoadwayEnvironment(LazySets.VPolytope(vertices), roadway, lane_id_per_player, radius)
end

function plot_wall_constraint() end

function construct_intersection_roadway(; ll, lw, turn_radius)

    x1 = [ -ll/3, lw/2]
	x2 = [ ll/3, lw/2]
	x3 = [ -ll/3, -lw/2]
	x4 = [ ll/3, -lw/2]
	x5 = [ -lw/2, ll/2]
	x6 = [ lw/2, ll/2]
	x7 = [ -lw/2, -ll/2]
	x8 = [ lw/2, -ll/2]
    x9 = [ -lw/2, lw/2]
	x10 = [ lw/2, lw/2]
	x11 = [ -lw/2, -lw/2]
	x12 = [ lw/2, -lw/2]
    
    vertices = Vector([x1, x9, x5, x6, x10, x2, x4, x12, x8, x7, x11, x3]) # intersection
    # vertices = Vector([x5, x6, x10, x2, x4, x12, x8, x7]) # T-junction
    roadway_opts = FourIntersectionRoadwayOptions(; lane_length = ll, lane_width = lw, turn_radius)
    roadway = build_roadway(roadway_opts)

    vertices, roadway
end

function construct_merging_roadway(; ll=3.0, lw=0.30, merging_point=1.2, merging_angle=π/12)
    roadway_opts = MergingRoadwayOptions(;
        lane_length=ll, lane_width=lw,
        merging_point=merging_point, merging_angle=merging_angle
    )
    roadway = build_roadway(roadway_opts)

    mp = merging_point
    θ = merging_angle

    # VPolytope vertices: convex hull of main highway + merging ramp
    # Main highway corners
    v1 = [0.0,  lw]    # top-left
    v2 = [ll,   lw]    # top-right
    v3 = [ll,  -lw]    # bottom-right
    # Ramp entry points (from merging_roadway.jl geometry)
    v4 = [mp + lw*tan(θ) - mp*cos(θ), -lw - mp*sin(θ)]  # ramp far corner (bottom)
    v5 = [mp - mp*cos(θ),             -mp*sin(θ)]         # ramp far corner (top)
    # Main highway bottom-left
    v6 = [0.0, -lw]

    vertices = Vector([v1, v2, v3, v4, v5, v6])

    vertices, roadway
end

function construct_env(num_player, ego_agent_id, vertices, roadway, collision_radius; ramp_merging = true)
    player_lane_id = 3 * ones(Int, num_player)
    if ramp_merging
        player_lane_id[ego_agent_id] = 4
    end
    environment = RoadwayEnvironment(vertices, roadway, player_lane_id, collision_radius)

    environment
end

function TrajectoryGamesBase.get_constraints(env::RoadwayEnvironment, player_idx)
    lane = env.roadway.lane[env.lane_id_per_player[player_idx]]
    walls = deepcopy(lane.wall)
    ri = env.radius
    for j = 1:length(walls)
        walls[j].p1 -= ri * walls[j].v
        walls[j].p2 -= ri * walls[j].v
    end
    function (state)
        position = state[1:2]
        # wall constraints
        wall_constraints = mapreduce(vcat, walls) do wall
            # finite-length wall constraint
            # left = max((position - wall.p1)' * (wall.p2 - wall.p1), 0)
            # right = max((position - wall.p2)' * (wall.p1 - wall.p2), 0)
            # product = (wall.p1 - position)' * wall.v
            # left * right * product

            # half-space constraint
            product = (wall.p1 - position)' * wall.v
        end
        # circle constraints
        if length(lane.circle) > 0
            # general circlar constraint
            # circle_constraints = mapreduce(vcat, lane.circle) do circle
            #     (position[1] - circle.x)^2 + (position[2] - circle.y)^2 - (circle.r + ri)^2
            # end

            # smoothened union of wall constraint
            # warning: this implementation is currently specialized for lane 13 and is not generalized for other lanes yet!
            products = map(2:3) do ii
                wall = walls[ii]
                product = (wall.p1 - position)' * wall.v
            end
            circle_constraints = [smooth_max(products[1], products[2]; sharpness = 5.0)]
        else
            circle_constraints = []
        end
        length(circle_constraints) > 0 ? circle_constraints : vcat(wall_constraints, circle_constraints)
    end
end

function smooth_max(vals...; sharpness = 3.0)
    # For improved numerical stability, we subtract the mean of the values
    c = mean(v * sharpness for v in vals)
    (1 / sharpness) * (c + log(sum(exp(sharpness * v - c) for v in vals)))
end

function construct_game(num_player; min_distance = 2 * collision_radius, hard_constraints,
    collision_avoidance_coefficient, environment, max_velocity, max_acceleration, max_ϕ, game_type = "highway",
    merging_point = 1.2, merging_angle = π/12, lane_width = 0.30,
    ego_lane_weight = 5.0, opp_lane_weight = 2.0, heading_weight = 3.0,
    cost_type = :original, horizon = 15,
    w_goal = 100.0, w_goal_running = 0.0, w_control_acc = 1.0, w_control_omega = 1.0, w_collision = 400.0)
    # Merging: no reverse (v >= 0); other games allow symmetric velocity
    v_lb = game_type == "merging" ? 0.0 : -max_velocity
    dynamics = BicycleDynamics(;
        l = 0.1,
        state_bounds = (; lb = [-Inf, -Inf, v_lb, -Inf], ub = [Inf, Inf, max_velocity, Inf]),
        control_bounds = (; lb = [-max_acceleration, -max_ϕ], ub = [max_acceleration, max_ϕ]),
        integration_scheme = :reverse_euler
    )
    if game_type == "highway"
        game = highway_game(num_player; min_distance, hard_constraints, collision_avoidance_coefficient,
            environment, dynamics)
    elseif game_type == "intersection"
        if cost_type == :potential
            game = intersection_game_potential(num_player; min_distance, hard_constraints,
                collision_avoidance_coefficient, environment, dynamics, horizon,
                w_goal, w_goal_running, w_control_acc, w_control_omega, w_collision)
        else
            game = intersection_game(num_player; min_distance, hard_constraints,
                collision_avoidance_coefficient, environment, dynamics)
        end
    elseif game_type == "merging"
        game = merging_game(num_player; min_distance, hard_constraints, collision_avoidance_coefficient,
            environment, dynamics, merging_point, merging_angle, lane_width,
            ego_lane_weight, opp_lane_weight, heading_weight)
    end
    game
end

#======== visualization =========#

function visualize_button!(figure, label)
    button = Makie.Button(figure; label, tellwidth = false)
    clicked = Makie.Observable(false)
    Makie.on(button.clicks) do n
        clicked[] = true
    end
    (; button, clicked)
end

function visualize_prediction(predicted_opponents_trajectory; visualization, ego_agent_id, rng = nothing)
    # strategy_ = deepcopy(strategy.substrategies)
    # deleteat!(strategy_, ego_agent_id)
    predicted_strategy_visualization = map(1:length(predicted_opponents_trajectory)) do ii
        substrategy = Makie.Observable(predicted_opponents_trajectory[ii])
        TrajectoryGamesBase.visualize!(visualization.environment_axis, substrategy; color = colorant"rgba(238, 29, 37, 1.0)")
        substrategy
    end
end

function visualize_prediction(predicted_opponents_strategy::ContingencyGames.ContingencyStrategy; visualization, ego_agent_id, rng = nothing)
    branch_strategies = predicted_opponents_strategy.fields.branch_strategies
    weights = predicted_opponents_strategy.fields.weights
    predicted_strategy_visualization = map(1:length(branch_strategies)) do ii
        substrategy = contingency2liftedstrategy(branch_strategies[ii], ii, rng)
        substrategy = Makie.Observable(substrategy)
        transparency = weights[ii]
        TrajectoryGamesBase.visualize!(visualization.environment_axis, substrategy; color = parse(Colorant, "rgba(238, 29, 37, $transparency)"))
        substrategy
    end
end

# Multi-opponent contingency prediction visualization (for 3+ player games)
function visualize_prediction(predicted_opponents_strategies::AbstractVector{<:ContingencyGames.ContingencyStrategy}; visualization, ego_agent_id, rng = nothing)
    opponent_colors = [
        (238, 29, 37),   # red
        (0, 100, 255),   # blue
        (255, 165, 0),   # orange
        (128, 0, 128),   # purple
    ]
    predicted_strategy_visualization = Makie.Observable[]
    for (opp_idx, opp_strategy) in enumerate(predicted_opponents_strategies)
        branch_strategies = opp_strategy.fields.branch_strategies
        weights = opp_strategy.fields.weights
        r, g, b = opponent_colors[min(opp_idx, length(opponent_colors))]
        for ii in 1:length(branch_strategies)
            substrategy = contingency2liftedstrategy(branch_strategies[ii], ii, rng)
            substrategy = Makie.Observable(substrategy)
            transparency = weights[ii]
            TrajectoryGamesBase.visualize!(visualization.environment_axis, substrategy; color = parse(Colorant, "rgba($r, $g, $b, $transparency)"))
            push!(predicted_strategy_visualization, substrategy)
        end
    end
    predicted_strategy_visualization
end

function visualize_players!(
    axis,
    players;
    ego_agent_id,
    opponents_id,
    marker = '➤',
    transparency = 1.0,
    markersize = 20, 
) 
    for player_i in 1:blocksize(players[], 1)
        player_color = player_i == ego_agent_id ? parse(Colorant, "rgba(238, 29, 37, $transparency)") : parse(Colorant, "rgba(46,139,87, $transparency)")
        position = Makie.@lift Makie.Point2f($players[Block(player_i)][1:2])
        rotation = Makie.@lift $players[Block(player_i)][4]
        Makie.scatter!(axis, position; rotation, color = player_color, marker = load("media/car"*string(player_i)*".png"), markersize = 35)
    end
end

function visualize_history!(axis, observation; marker = '*', markersize = 15)
    for jj in 1:(observation[][1] |> blocks |> length)
        for ii in 1:length(observation[])
            position = Makie.@lift Makie.Point2f($observation[ii][Block(jj)][1:2])
            Makie.scatter!(axis, position; color = colorant"orange", marker, markersize)
        end
    end
end

function visualize_players_without_vel_digit!(
    axis,
    players;
    ego_agent_id,
    opponents_id,
    marker = '➤', 
    markersize = 20,
)
    for player_i in 1:blocksize(players[], 1)
        player_color = player_i == ego_agent_id ? colorant"yellow" : colorant"blue"
        position = Makie.@lift Makie.Point2f($players[Block(player_i)][1:2])
        rotation = Makie.@lift $players[Block(player_i)][3]
        Makie.scatter!(axis, position; rotation, color = player_color, marker, markersize)
    end
end

function visualize_obstacle_bounds!(
    axis,
    players;
    obstacle_radius = 1.0,
    ego_agent_id,
    opponents_id
)
    for player_i in 1:blocksize(players[], 1)
        player_color = player_i == ego_agent_id ? colorant"rgba(238, 29, 37, 1.0)" : colorant"rgba(46,139,87, 1.0)"
        position = Makie.@lift Makie.Point2f($players[Block(player_i)][1:2])
        Makie.scatter!(
            axis,
            position;
            color = (player_color, 0.4),
            markersize = 2 * obstacle_radius,
            markerspace = :data,
        )
    end
end

function TrajectoryGamesBase.visualize!(
    canvas,
    γ::Makie.Observable{<:LiftedTrajectoryStrategy};
    color = :black,
    weight_offset = 0.0,
    markersize_range = [8, 16],
)
    horizon = γ[].trajectories[1].xs |> length
    Δ = (markersize_range[2]-markersize_range[1]) / (horizon-1)
    for ii in 1:horizon
        pos = Makie.@lift Makie.Point2f($γ.trajectories[1].xs[ii][1:2])
        rotation = Makie.@lift $γ.trajectories[1].xs[ii][4]
        Makie.scatter!(canvas, pos; rotation, color, markersize = markersize_range[1]+Δ*(ii-1))
    end
    # trajectory_colors = Makie.@lift([(color, w + weight_offset) for w in $γ.weights])
    # Makie.series!(canvas, γ; color = trajectory_colors, linewidth=3.5)
end

function visualize!(figure, game, pointmasses, strategy; targets = nothing, obstacle_radius = 0.0, 
    ego_agent_id = nothing, opponents_id = nothing)

    ll = game.env.roadway.opts.lane_length
    lw = game.env.roadway.opts.lane_width

    num_player = length(strategy.substrategies)
    player_colors = map(1:num_player) do ii
        color = ii == ego_agent_id ? colorant"rgba(238, 29, 37, 1.0)" : colorant"rgba(46,139,87,1.0)"
    end

    environment_axis = create_environment_axis(figure[1, 1], game.env; title = "Game")
    Makie.hidedecorations!(environment_axis)

    pointmasses = Makie.Observable(pointmasses)
    visualize_players!(environment_axis, pointmasses; ego_agent_id, opponents_id)
    if obstacle_radius > 0
        visualize_obstacle_bounds!(environment_axis, pointmasses; 
        obstacle_radius, ego_agent_id, opponents_id)
    end

    strategy = Makie.Observable(strategy)
    TrajectoryGamesBase.visualize!(environment_axis, strategy; colors = player_colors)
    if !isnothing(targets)
        targets = Makie.Observable(targets)
        visualize_targets!(environment_axis, targets)
    end

    skip_button = visualize_button!(figure, "Skip")
    stop_button = visualize_button!(figure, "Stop")
    pause_button = visualize_button!(figure, "Pause")
    continue_button = visualize_button!(figure, "Continue")
    button_grid = Makie.GridLayout(tellwidth = false)
    button_grid[1, 1] = skip_button.button
    button_grid[1, 2] = stop_button.button
    button_grid[1, 3] = pause_button.button
    button_grid[1, 4] = continue_button.button
    figure[2, 1] = button_grid

    Makie.xlims!(environment_axis, -0.6 * ll, 0.6 * ll)
    Makie.ylims!(environment_axis, -0.6 * ll, 0.6 * ll) 

    (; pointmasses, strategy, targets, environment_axis, skip_button, stop_button, pause_button, continue_button)
end

mutable struct ExtraVisualization
    history::Any
    goal_estimates::Any
    VAE_samples::Any
end

function visualize_mle_estimates!(axis, estimate; t, n_sim_steps)
    markersize_range = [4, 25]
    Δ = (markersize_range[2]-markersize_range[1])/(n_sim_steps)
    markersize = markersize_range[1] + Δ*t
    Makie.scatter!(axis, estimate[Block(2)][1], estimate[Block(2)][2]; marker = :star4, markersize, color = colorant"green")
end

function visualize_targets!(
    axis,
    targets;
    player_colors = range(colorant"red", colorant"green", length = blocksize(targets[], 1)),
    marker = :diamond,
)
    for player_i in 1:blocksize(targets[], 1)
        color = player_colors[player_i]
        target = Makie.@lift Makie.Point2f($targets[Block(player_i)])
        Makie.scatter!(axis, target; color, marker, markersize = 20)
    end
end

function TrajectoryGamesBase.visualize!(canvas, environment::RoadwayEnvironment; color = colorant"rgba(225, 242, 251, 1.0)") #(19, 45, 82, 1.0)")
    geometry = GeometryBasics.Polygon(GeometryBasics.Point{2}.(environment.set.vertices))
    Makie.poly!(canvas, geometry; color)

    if environment.roadway.opts isa MergingRoadwayOptions
        _visualize_merging!(canvas, environment)
    else
        _visualize_intersection!(canvas, environment)
    end
end

function _visualize_intersection!(canvas, environment::RoadwayEnvironment)
	ll = environment.roadway.opts.lane_length
	lw = environment.roadway.opts.lane_width

    x1 = [ -ll/3, lw/2]
	x2 = [ ll/3, lw/2]
	x3 = [ -ll/3, -lw/2]
	x4 = [ ll/3, -lw/2]
	x5 = [ -lw/2, ll/2]
	x6 = [ lw/2, ll/2]
	x7 = [ -lw/2, -ll/2]
	x8 = [ lw/2, -ll/2]
	x9 = [ -lw/2, lw/2]
	x10 = [ lw/2, lw/2]
	x11 = [ -lw/2, -lw/2]
	x12 = [ lw/2, -lw/2]
	x13 = [ -ll/3, 0.]
	x14 = [ -lw/2, 0.]
	x15 = [ lw/2, 0.]
	x16 = [ ll/3, 0.]
	x17 = [ 0., ll/2]
	x18 = [ 0., lw/2]
	x19 = [ 0., -lw/2]
	x20 = [ 0., -ll/2]

    Makie.lines!(canvas, [x5[1], x9[1]], [x5[2], x9[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 10)
    Makie.lines!(canvas, [x11[1], x7[1]], [x11[2], x7[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 10)
    Makie.lines!(canvas, [x1[1], x9[1] .+ 0.006], [x1[2], x9[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 10)
    Makie.lines!(canvas, [x3[1], x11[1] .+ 0.006], [x3[2], x11[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 10)
    Makie.lines!(canvas, [x6[1], x10[1]], [x6[2], x10[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 10)
    Makie.lines!(canvas, [x12[1], x8[1]], [x12[2], x8[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 10)
    Makie.lines!(canvas, [x10[1] .- 0.006, x2[1]], [x10[2], x2[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 10)
    Makie.lines!(canvas, [x12[1] .- 0.006, x4[1]], [x12[2], x4[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 10)
    Makie.lines!(canvas, [x17[1], x18[1]], [x17[2], x18[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 4, linestyle = :dash)
    Makie.lines!(canvas, [x13[1], x14[1]], [x13[2], x14[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 4, linestyle = :dash)
    Makie.lines!(canvas, [x15[1], x16[1]], [x15[2], x16[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 4, linestyle = :dash)
    Makie.lines!(canvas, [x19[1] .- 0.006, x20[1]], [x19[2], x20[2]]; color = colorant"rgba(39, 126, 192, 1.0)", linewidth = 4, linestyle = :dash)
end

function _visualize_merging!(canvas, environment::RoadwayEnvironment)
    ll = environment.roadway.opts.lane_length
    lw = environment.roadway.opts.lane_width
    mp = environment.roadway.opts.merging_point
    θ  = environment.roadway.opts.merging_angle
    line_color = colorant"rgba(39, 126, 192, 1.0)"

    # Main highway boundaries
    Makie.lines!(canvas, [0.0, ll], [ lw,  lw]; color = line_color, linewidth = 10)  # top wall
    Makie.lines!(canvas, [0.0, ll], [-lw, -lw]; color = line_color, linewidth = 10)  # bottom wall
    # Left/right boundary caps
    Makie.lines!(canvas, [0.0, 0.0], [-lw, lw]; color = line_color, linewidth = 10)  # left cap
    Makie.lines!(canvas, [ll,  ll],  [-lw, lw]; color = line_color, linewidth = 10)  # right cap
    # Lane divider (dashed center line)
    Makie.lines!(canvas, [0.0, ll], [0.0, 0.0]; color = line_color, linewidth = 4, linestyle = :dash)

    # Merging ramp boundaries (from merging_roadway.jl geometry)
    x7  = [mp, 0.0]
    x8  = [mp + lw*tan(θ), -lw]
    x11 = [mp - mp*cos(θ), -mp*sin(θ)]
    x12 = [mp + lw*tan(θ) - mp*cos(θ), -lw - mp*sin(θ)]
    # Upper ramp wall: x11 → x7
    Makie.lines!(canvas, [x11[1], x7[1]], [x11[2], x7[2]]; color = line_color, linewidth = 10)
    # Lower ramp wall: x12 → x8
    Makie.lines!(canvas, [x12[1], x8[1]], [x12[2], x8[2]]; color = line_color, linewidth = 10)
end

#================== other ================#

function sample_random_initial_guess(; rng, lw, collision_radius, ego_agent_id, goal, num_player)
    x = rand(rng, Distributions.Uniform(-(lw/2-collision_radius), (lw/2)*2))
    y = rand(rng, Distributions.Uniform(-(lw/2)*2, -collision_radius))
    random_goal = mortar([[x, y] for ii in 1:num_player])
    random_goal[Block(ego_agent_id)] = goal[Block(ego_agent_id)] # ego goal known
    random_goal
end

function solve_game_with_resolve!(receding_horizon_strategy, game, system_state)
    """
    solve forward game, resolve with constant velocity rollout as initialization if solve failed
    """
    strategy = MCPGameSolver.solve_trajectory_game!(receding_horizon_strategy.solver, 
        game, system_state, receding_horizon_strategy; receding_horizon_strategy.solve_kwargs...)
    if receding_horizon_strategy.solution_status != PATHSolver.MCP_Solved
        @info "Solve failed, re-initializing..."
        receding_horizon_strategy.last_solution = nothing
        receding_horizon_strategy.solution_status = nothing
        strategy = MCPGameSolver.solve_trajectory_game!(receding_horizon_strategy.solver, 
            game, system_state, receding_horizon_strategy; receding_horizon_strategy.solve_kwargs...)
    end

    strategy
end

function check_solver_status!(
    receding_horizon_strategy_ego, strategy, 
    strategy_ego, game, system_state, ego_agent_id, horizon, max_acceleration, rng
)
    """
    Check solver status, if failed, overwrite with an emergency strategy
    """
    solving_status = receding_horizon_strategy_ego.solution_status
    if solving_status == PATHSolver.MCP_Solved
        strategy.substrategies[ego_agent_id] = strategy_ego.substrategies[ego_agent_id]
    else
        dummy_substrategy, _ = create_dummy_strategy(game, system_state, 
            control_dim(game.dynamics.subsystems[ego_agent_id]), horizon, ego_agent_id, rng;
            max_acceleration = max_acceleration, strategy_type = "max_acceleration")
        strategy.substrategies[ego_agent_id] = dummy_substrategy
    end

    solving_status
end

function construct_observation_index_set(;
    num_player, ego_agent_id, vector_size, state_dimension, mcp_game,
)
    observation_idx_set = mapreduce(vcat, 1:num_player) do ii
        # if ii != ego_agent_id
        index = []
        for jj in 1:vector_size
            offset = state_dimension * (jj - 1)
            # partial observation
            index = vcat(index, mcp_game.index_sets.τ_idx_set[ii][[offset + 1, offset + 2, offset + 4]])
        end     
        # else
        #     index = []
        # end
        # # full observation
        # index = ii != ego_agent_id ? mcp_game.index_sets.τ_idx_set[ii][1:(vector_size * state_dimension)] : []
        index
    end
    sort!(observation_idx_set)

    observation_idx_set
end

function erase_last_solution!(receding_horizon_strategy)
    # clean up the last solution
    receding_horizon_strategy.last_solution = nothing
    receding_horizon_strategy.solution_status = nothing
end

function create_dummy_strategy(game, system_state, control_dimension, horizon, player_id, rng;
    max_acceleration = nothing, strategy_type = "zero_input")
    @assert strategy_type in ["zero_input", "max_acceleration"] "Please give a valid strategy type."
    if strategy_type == "zero_input"
    dummy_strategy = (x, t) -> zeros(control_dimension)
    else
        dummy_strategy = let
            function max_acc_strategy(x, t)
                control = zeros(control_dimension)
                if x[3] >= 0
                    control[1] = -max_acceleration
                elseif x[3] < 0
                    control[1] = max_acceleration
                end
                # double integrator dynamics
                # if x[4] >= 0
                #     control[2] = -max_acceleration
                # end
                control
            end
        end
    end

    dummy_xs = rollout(game.dynamics.subsystems[player_id], 
        dummy_strategy, system_state[Block(player_id)], horizon + 1).xs
    dummy_us = rollout(game.dynamics.subsystems[player_id], 
        dummy_strategy, system_state[Block(player_id)], horizon + 1).us
    dummy_trajectory = (; xs = dummy_xs, us = dummy_us)
    
    (; dummy_substrategy = LiftedTrajectoryStrategy(player_id, [dummy_trajectory], [1], nothing, rng, Ref(0)), 
        dummy_trajectory)
end

function construct_intersection_dataset(game, horizon, rng, num_player, ego_agent_id, collision_radius, number_trials;
    max_velocity = 0.5, vertices, start_proximity = :normal, ego_start_proximity = nothing, opponent_start_proximity = nothing)
    println("Sampling initial states and goals for $num_player players...")
    ll = game.env.roadway.opts.lane_length
    lw = game.env.roadway.opts.lane_width
    turn_radius = game.env.roadway.opts.turn_radius

    # Define initial states and goals for each player based on their lane
    # Player 1 (ego): south lane (lane 10) - going north
    # Player 2: north lane (lane 13) - going south (original opponent)
    # Player 3: west lane (lane 1) - going east
    # Player 4: east lane (lane 4) - going west

    # start_proximity controls how close to the intersection agents begin:
    #   :normal     → ll/4 to ll/5 from center (~0.4-0.5, init_dist ~0.85)
    #   :close      → ll/6 to ll/8 from center (~0.25-0.33, init_dist ~0.5)
    #   :very_close → ll/8 to ll/12 from center (~0.17-0.25, init_dist ~0.35)
    #   :far        → ll/3 to ll/2.5 from center (~0.67-0.8)
    # ego_start_proximity / opponent_start_proximity override per-agent if provided
    function _proximity_to_range(prox, ll)
        if prox == :close
            (ll/8.0, ll/6.0)
        elseif prox == :very_close
            (ll/12.0, ll/8.0)
        elseif prox == :far
            (ll/3.0, ll/2.5)
        else  # :normal
            (ll/5.0, ll/4.0)
        end
    end
    ego_range = _proximity_to_range(isnothing(ego_start_proximity) ? start_proximity : ego_start_proximity, ll)
    opp_range = _proximity_to_range(isnothing(opponent_start_proximity) ? start_proximity : opponent_start_proximity, ll)

    # Initial positions for each player (state: [x, y, velocity, heading])
    function get_initial_state(player_id, rng, ll, lw, collision_radius)
        pr = player_id == ego_agent_id ? ego_range : opp_range
        if player_id == 1  # south lane going north
            [lw/4, rand(rng, Distributions.Uniform(-pr[2], -pr[1])), 0.0, π/2]
        elseif player_id == 2  # north lane going south
            [-lw/4, rand(rng, Distributions.Uniform(pr[1], pr[2])), 0.0, -π/2]
        elseif player_id == 3  # west lane going east
            [rand(rng, Distributions.Uniform(-pr[2], -pr[1])), -lw/4, 0.0, 0.0]
        elseif player_id == 4  # east lane going west
            [rand(rng, Distributions.Uniform(pr[1], pr[2])), lw/4, 0.0, π]
        else
            error("Unsupported player_id: $player_id. Only 1-4 players supported.")
        end
    end

    initial_state_set = map(1:number_trials) do ii
        states = [get_initial_state(jj, rng, ll, lw, collision_radius) for jj in 1:num_player]
        mortar(states)
    end

    # Goal distributions for opponents (players 2, 3, 4)
    # Each opponent can go straight or turn
    normal_distribution_left_turn = MvNormal([1.5*lw/2, -0.5*lw/2], PDiagMat([((lw/2)/16)^2, ((lw/2-2*collision_radius)/6)^2]))
    normal_distribution_straight = MvNormal([-0.5*lw/2, -1.5*lw/2], PDiagMat([((lw/2-2*collision_radius)/6)^2, ((lw/2)/16)^2]))
    opponent_goal_distribution = MixtureModel(MvNormal[normal_distribution_left_turn, normal_distribution_straight])

    # Sample goals for all opponents
    num_opponents = num_player - 1
    opponent_goal_samples = [rand(rng, opponent_goal_distribution, number_trials) for _ in 1:num_opponents]

    # Define goal position for each player
    function get_goal(player_id, trial_idx, ll, lw, collision_radius, opponent_goal_samples)
        if player_id == 1  # ego goal (known) - going north
            [lw/4, ll/4]
        else
            # Opponent goals sampled from distribution
            opp_idx = player_id - 1
            samples = opponent_goal_samples[opp_idx]
            x = clamp(samples[1, trial_idx], -(lw/2 - collision_radius), Inf)
            y = clamp(samples[2, trial_idx], -Inf, -collision_radius)
            [x, y]
        end
    end

    goal_dataset = map(1:number_trials) do ii
        goals = [get_goal(jj, ii, ll, lw, collision_radius, opponent_goal_samples) for jj in 1:num_player]
        mortar(goals)
    end

    initial_state_set, goal_dataset, opponent_goal_distribution
end

function construct_merging_dataset(game, horizon, rng, num_player, ego_agent_id,
        collision_radius, number_trials;
        max_velocity=0.2, vertices)

    println("Sampling initial states and goals for merging scenario ($num_player players)...")
    ll = game.env.roadway.opts.lane_length
    lw = game.env.roadway.opts.lane_width
    mp = game.env.roadway.opts.merging_point
    θ  = game.env.roadway.opts.merging_angle

    # Geometry (ll=3.0, mp=1.2, angle=π/12) ensures:
    #   - Both vehicles converge on the merge point (x ≈ mp) at similar times
    #   - Goals are just past the merge point → reachable within 76 steps
    #   - Collision avoidance forces game-theoretic interaction at the merge zone
    #   - Lane-keeping cost in merging_game keeps ego on ramp
    #
    # Player 1 (ego): on merging ramp (lane 5: merging_right)
    #   Ramp centerline: y(x) = -lw/2 - (mp - x)*tan(θ)  for x < mp
    #   heading = θ
    #
    # Player 2 (opponent): on main highway right lane (lane 3: straight_both)
    #   heading = 0, y = -lw/2

    min_init_dist = 4 * collision_radius  # minimum initial distance between agents

    function get_initial_state_merging(player_id, rng)
        if player_id == 1  # ego on ramp, upstream of merge point
            # Place ego 20-60% up the ramp (further back to allow approach)
            s = rand(rng, Distributions.Uniform(mp * 0.2, mp * 0.6))
            x = mp + lw/2*tan(θ) - (mp - s)*cos(θ)
            y = -lw/2 - (mp - s)*sin(θ)
            v0 = rand(rng, Distributions.Uniform(0.05, max_velocity))
            [x, y, v0, θ]
        elseif player_id == 2  # opponent on highway, upstream of merge point
            x_start = rand(rng, Distributions.Uniform(0.1, mp * 0.5))
            v0 = rand(rng, Distributions.Uniform(0.05, max_velocity))
            [x_start, -lw/2, v0, 0.0]
        else
            error("Merging scenario currently supports 2 players only.")
        end
    end

    # Sample initial states with minimum distance guarantee
    initial_state_set = map(1:number_trials) do ii
        for attempt in 1:50
            states = [get_initial_state_merging(jj, rng) for jj in 1:num_player]
            init = mortar(states)
            if norm(init[Block(1)][1:2] - init[Block(2)][1:2]) >= min_init_dist
                return init
            end
        end
        # Fallback: force separation by placing ego further back
        states = [get_initial_state_merging(jj, rng) for jj in 1:num_player]
        mortar(states)
    end

    # Ego goal: right lane just past merge junction
    ego_goal_x = mp + 0.5
    ego_goal = [ego_goal_x, -lw/2]

    # Opponent bimodal goals:
    #   Mode 1 (stay right / blocking): further downstream so opponent passes merge zone first
    #   Mode 2 (yield / lane change):   same x as ego, but in left lane → no conflict
    opp_stay_right_x = mp + 1.0   # ahead of ego → opponent passes through first
    opp_yield_left_x = mp + 0.5   # same x as ego, different lane

    normal_distribution_stay_right = MvNormal(
        [opp_stay_right_x, -lw/2],
        PDiagMat([(lw/6)^2, (lw/8)^2])
    )
    normal_distribution_yield_left = MvNormal(
        [opp_yield_left_x,  lw/2],
        PDiagMat([(lw/6)^2, (lw/8)^2])
    )
    opponent_goal_distribution = MixtureModel(
        MvNormal[normal_distribution_stay_right, normal_distribution_yield_left]
    )

    opponent_goal_samples = rand(rng, opponent_goal_distribution, number_trials)

    goal_dataset = map(1:number_trials) do ii
        opp_goal = opponent_goal_samples[:, ii]
        opp_goal[1] = clamp(opp_goal[1], mp, ll - collision_radius)
        opp_goal[2] = clamp(opp_goal[2], -lw + collision_radius, lw - collision_radius)
        mortar([ego_goal, opp_goal])
    end

    initial_state_set, goal_dataset, opponent_goal_distribution
end

function compute_distance(system_state)
    num_player = blocksizes(system_state) |> only |> length
    distance = mapreduce(vcat, 1:(num_player - 1)) do player_i
        mapreduce(vcat, (player_i + 1):num_player) do paired_player
            norm(system_state[Block(player_i)][1:2] - system_state[Block(paired_player)][1:2])
        end
    end 
end

function initialize_result_data(; solver_string_lst)
    result_data = Dict()
    for solver in solver_string_lst
        result_data[solver] = []
    end
    result_data
end

function initialize_episode_data()
    episode_data = (; beliefs = (; weights = [], supports = []),
        states = [], true_goal = [], predicted_opponents_trajectory = [],
        goal_estimation = [], controls = [],
        solving_time = [], infeasible_solve = [],
        min_distance = [],        # Min inter-agent distance per timestep
        risk_weights = [],        # MARC-CVaR: CVaR q_k per timestep
    )
end

function load_episode_data!(; episode_data, solver_string, system_state, control, goal, time_exec,
    goal_estimation, predicted_opponents_trajectory, belief, solve_status,
    risk_weights_step = nothing)
    push!(episode_data.states, system_state)
    push!(episode_data.controls, control)
    push!(episode_data.true_goal, goal)
    # Compute min inter-agent distance
    num_p = blocksize(system_state, 1)
    min_dist = Inf
    for i in 1:(num_p-1)
        for j in (i+1):num_p
            d = norm(system_state[Block(i)][1:2] - system_state[Block(j)][1:2])
            min_dist = min(min_dist, d)
        end
    end
    push!(episode_data.min_distance, min_dist)
    if !isnothing(predicted_opponents_trajectory)
        push!(episode_data.predicted_opponents_trajectory, predicted_opponents_trajectory)
    end
    if !isnothing(time_exec)
        push!(episode_data.solving_time, time_exec)
    end
    if solver_string in CONTINGENCY_PLANNERS
        push!(episode_data.beliefs.weights, [belief[1].weight, belief[2].weight])
        push!(episode_data.beliefs.supports, [belief[1].cost_parameters, belief[2].cost_parameters])
        infeasible_solve = (solve_status == PATHSolver.MCP_Solved || solve_status == :Solved) ? 0 : 1
        push!(episode_data.infeasible_solve, infeasible_solve)
        # Risk planner metadata
        if !isnothing(risk_weights_step)
            push!(episode_data.risk_weights, risk_weights_step)
        end
    else
        push!(episode_data.goal_estimation, goal_estimation)
    end
end

function compute_state_estimation(previous_state, system_state, num_player; dt = 0.1)
    estimated_state = deepcopy(previous_state)
    for ii in 1:num_player
        estimated_velocity = ()
        estimated_state[Block(ii)][3:4] = (system_state[Block(ii)][1:2] - previous_state[Block(ii)][1:2]) / dt
    end
    estimated_state
end

function update_observation_vec!(; solver_string, xs_observation, xs_pre, system_state, num_player, ego_agent_id, previous_state, vector_size)
    if !(solver_string in CONTINGENCY_PLANNERS)
        push!(xs_observation, reduce(vcat, [system_state[Block(ii)][[1, 2, 4]] for ii in 1:num_player])) # partial observation
        # push!(xs_observation, reduce(vcat, [system_state[Block(ii)] for ii in 1:num_player if ii != ego_agent_id])) # full observation
        estimated_state = previous_state # compute_state_estimation(previous_state, system_state, num_player)
        push!(xs_pre, estimated_state)
        if length(xs_observation) > vector_size
            popfirst!(xs_observation)
            popfirst!(xs_pre)
        end
    elseif solver_string in CONTINGENCY_PLANNERS
        ego_agent_id == 1 || throw(ArgumentError("Ego agent must have an index 1."))
        if length(xs_observation) == 0
            for ii in 1:num_player
                push!(xs_observation, Vector{Any}[])
            end
        end
        for ii in 1:num_player
            if ii == ego_agent_id
                push!(xs_observation[ii], [system_state[Block(ii)][2]])
            else
                push!(xs_observation[ii], system_state[Block(ii)][[1, 2, 4]])     
            end
        end
        if length(xs_observation[1]) > vector_size
            for ii in 1:num_player
                popfirst!(xs_observation[ii])
            end
        end
    end
end  

function extract_observation(xs_observation; ego_agent_id, num_player, observation_dim = 3)
    xs_observation[1] |> length == num_player * observation_dim || throw(ArgumentError("Wrong observation vector dimension."))
    ego_agent_id == 1 || throw(ArgumentError("Ego agent must have an index 1."))
    map(1:num_player) do ii
        if ii == ego_agent_id
            obs = map(1:length(xs_observation)) do tt
                xs_observation[tt][2]
            end
        else
            obs = map(1:length(xs_observation)) do tt
                offset = (ii-1)*observation_dim
                xs_observation[tt][offset+1:offset+observation_dim]
            end
        end
        obs
    end
end

function my_norm_sqr(x)
    x'*x
end


function my_norm(x; regularization= 1e-4)
    sqrt(sum(x' * x) + regularization)
end

#============ Planning (forward game) ================#

function contingency2liftedstrategy(contingency_strategy, strategy_id, rng = nothing)
    LiftedTrajectoryStrategy(strategy_id, 
        [(; contingency_strategy.xs, contingency_strategy.us)], [1], nothing, rng, Ref(0))
end

function solve_contingency_game_with_warm_start(; contingency_game_solver, contingency_game, initial_belief, last_solution)          
    if !isnothing(last_solution)
        initial_guess = last_solution.status == PATHSolver.MCP_Solved ? last_solution.z : nothing
    else
        initial_guess = nothing
    end
    solve_contingency_game(contingency_game_solver, contingency_game, initial_belief; initial_guess)
end

function apply_braking!(; strategy, game, system_state, ego_agent_id, horizon, max_acceleration, rng)    
    braking_strategy, _ = create_dummy_strategy(game, system_state, 
    control_dim(game.dynamics.subsystems[ego_agent_id]), horizon, ego_agent_id, rng;
    max_acceleration = max_acceleration, strategy_type = "max_acceleration")
    strategy.substrategies[ego_agent_id] = braking_strategy
end

function apply_ego_contingency_plan!(; strategy, strategy_ego, ego_agent_id, system_state, rng)
    strategy_ego.xs[1] = system_state[Block(ego_agent_id)] # hack for numerical deviations
    push!(strategy_ego.xs, strategy_ego.xs[end]) # a hack to fix length gap between two types of strategies
    converted_strategy_ego = contingency2liftedstrategy(strategy_ego, 1, rng)
    strategy.substrategies[ego_agent_id] = converted_strategy_ego
end



