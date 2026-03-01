#==========================================

Definition of a few traffic games

==========================================#

"""
    contingency_collision_avoidance_constraints(num_players, min_distance)

Coupling constraints compatible with BOTH the regular MCP solver and the contingency game solver.
- Regular solver calls: coupling_constraints(xs_trajectory, us_trajectory)
- Contingency solver calls: coupling_constraints(x_single_state, hypothesis_index::Int)
Dispatches based on whether the second argument is an Integer.
"""
function contingency_collision_avoidance_constraints(num_players, min_distance)
    function coupling_constraint(first_arg, second_arg=nothing)
        if second_arg isa Integer || isnothing(second_arg)
            # Contingency solver: first_arg is a single joint state (BlockVector)
            mapreduce(vcat, 1:(num_players - 1)) do player_i
                mapreduce(vcat, (player_i + 1):num_players) do paired_player
                    [my_norm_sqr(first_arg[Block(player_i)][1:2] - first_arg[Block(paired_player)][1:2]) -
                        min_distance^2]
                end
            end
        else
            # Regular MCP solver: first_arg is a trajectory (Vector of joint states)
            mapreduce(vcat, 1:(num_players - 1)) do player_i
                mapreduce(vcat, (player_i + 1):num_players) do paired_player
                    map(first_arg) do x
                        my_norm_sqr(x[Block(player_i)][1:2] - x[Block(paired_player)][1:2]) -
                            min_distance^2
                    end
                end
            end
        end
    end
end

function intersection_game(
    num_players;
    environment,
    min_distance = 1.0,
    hard_constraints = true,
    collision_avoidance_coefficient = 0,
    dynamics = planar_double_integrator(;
        state_bounds = (; lb = [-Inf, -Inf, -0.8, -0.8], ub = [Inf, Inf, 0.8, 0.8]),
        control_bounds = (; lb = [-10, -10], ub = [10, 10]),
    ),
)
    cost = let
        function target_cost(x, context_state)
            # px, py, v, θ = x
            my_norm_sqr(x[1:2] - context_state[1:2])
        end
        function control_cost(u)
            a, δ = u
            my_norm_sqr(u)
        end
        function collision_cost(x, i)
            cost = map([1:(i - 1); (i + 1):num_players]) do paired_player
                max(0.0, min_distance + 0.0225 - my_norm(x[Block(i)][1:2] - x[Block(paired_player)][1:2]))^3
            end
            total_cost = sum(cost) 
        end
        TimeSeparableTrajectoryGameCost(
            mean,
            GeneralSumCostStructure(),
            1.0,
        ) do x, u, t, θ
            # TODO: continue here: convert cost function to be time separable,
            # We need this so that we can disable beyond a specific stage in the contingency game solver
            map(1:num_players) do i
                if :cost_parameters in fieldnames(typeof(θ))
                    cost = 1.0 * target_cost(x[Block(i)], θ.cost_parameters[Block(i)]) +
                                0.1 * control_cost(u[Block(i)]) +
                                collision_avoidance_coefficient * collision_cost(x, i)
                else
                    cost = 1.0 * target_cost(x[Block(i)], θ[Block(i)]) +
                                0.1 * control_cost(u[Block(i)]) +
                                collision_avoidance_coefficient * collision_cost(x, i) 
                end
            end
        end
    end
    dynamics = ProductDynamics([dynamics for _ in 1:num_players])
    coupling_constraints = hard_constraints ? 
        contingency_collision_avoidance_constraints(num_players, min_distance) : nothing
    TrajectoryGame(dynamics, cost, environment, coupling_constraints)
end

function intersection_game_potential(
    num_players;
    environment,
    min_distance = 1.0,
    hard_constraints = true,
    collision_avoidance_coefficient = 0,
    dynamics = planar_double_integrator(;
        state_bounds = (; lb = [-Inf, -Inf, -0.8, -0.8], ub = [Inf, Inf, 0.8, 0.8]),
        control_bounds = (; lb = [-10, -10], ub = [10, 10]),
    ),
    horizon = 15,
    w_goal = 100.0,
    w_goal_running = 0.0,
    w_control_acc = 1.0,
    w_control_omega = 1.0,
    w_collision = 400.0,
)
    cost = let
        function target_cost(x, context_state, t)
            # Small running cost regularizes KKT conditions for off-lane initial states
            cost = w_goal_running * my_norm_sqr(x[1:2] - context_state[1:2])
            # Large terminal cost at final timestep (potential game structure)
            if t == horizon
                cost += w_goal * my_norm_sqr(x[1:2] - context_state[1:2])
            end
            cost
        end
        function control_cost(u)
            a, δ = u
            w_control_acc * a^2 + w_control_omega * δ^2
        end
        function collision_cost(x, i)
            cost = map([1:(i - 1); (i + 1):num_players]) do paired_player
                # Squared penalty, no offset (matching Python: max(0, margin - dist)^2)
                max(0.0, min_distance - my_norm(x[Block(i)][1:2] - x[Block(paired_player)][1:2]))^2
            end
            total_cost = sum(cost)
        end
        TimeSeparableTrajectoryGameCost(
            sum,                        # sum aggregation (not mean)
            GeneralSumCostStructure(),
            1.0,
        ) do x, u, t, θ
            map(1:num_players) do i
                if :cost_parameters in fieldnames(typeof(θ))
                    target_cost(x[Block(i)], θ.cost_parameters[Block(i)], t) +
                        control_cost(u[Block(i)]) +
                        w_collision * collision_cost(x, i)
                else
                    target_cost(x[Block(i)], θ[Block(i)], t) +
                        control_cost(u[Block(i)]) +
                        w_collision * collision_cost(x, i)
                end
            end
        end
    end
    dynamics = ProductDynamics([dynamics for _ in 1:num_players])
    coupling_constraints = hard_constraints ?
        contingency_collision_avoidance_constraints(num_players, min_distance) : nothing
    TrajectoryGame(dynamics, cost, environment, coupling_constraints)
end

function highway_game(
    num_players;
    environment,
    min_distance=1.0,
    hard_constraints=true,
    collision_avoidance_coefficient=0,
    dynamics=planar_double_integrator(;
        state_bounds=(; lb=[-Inf, -Inf, -0.8, -0.8], ub=[Inf, Inf, 0.8, 0.8]),
        control_bounds=(; lb=[-10, -10], ub=[10, 10]),
    ),
)
    ll = environment.roadway.opts.lane_length
    cost = let
        function target_cost(x, context_state)
            px, py, v, θ = x
            1.0 * (py - context_state[1])^2 + ((1.0 - tanh(4 * (px - (ll - 1.65)))) / 2) * (v * cos(θ) - context_state[2])^2 + 0.2 * θ^2
        end
        function control_cost(u)
            a, δ = u
            a^2 + δ^2
        end
        function collision_cost(x, i)
            cost = map([1:(i-1); (i+1):num_players]) do paired_player
                max(0.0, min_distance + 0.0225 - my_norm(x[Block(i)][1:2] - x[Block(paired_player)][1:2]))^3 # with coefficient of 500
            end
            total_cost = sum(cost)
        end

        TimeSeparableTrajectoryGameCost(
            mean,
            GeneralSumCostStructure(),
            1.0,
        ) do x, u, t, θ
            # TODO: continue here: convert cost function to be time separable,
            # We need this so that we can disable beyond a specific stage in the contingency game solver
            map(1:num_players) do i
                collision_avoidance_coefficient = i == 2 ? 0 : collision_avoidance_coefficient
                1.0 * target_cost(x[Block(i)], θ.cost_parameters[Block(i)]) +
                0.1 * control_cost(u[Block(i)]) +
                collision_avoidance_coefficient * collision_cost(x, i)
            end
        end
    end
    dynamics = ProductDynamics([dynamics for _ in 1:num_players])
    coupling_constraints = hard_constraints ?
                           shared_collision_avoidance_coupling_constraints(num_players, min_distance) : nothing
    TrajectoryGame(dynamics, cost, environment, coupling_constraints)
end

function one_dim_highway_game(
    num_players;
    environment,
    min_distance = 1.0,
    hard_constraints = true,
    collision_avoidance_coefficient = 0,
    dynamics = one_dim_planar_double_integrator(;
        state_bounds = (; lb = [-Inf, -Inf, -0.8, -0.8], ub = [Inf, Inf, 0.8, 0.8]),
        control_bounds = (; lb = [-10, -10], ub = [10, 10]),
    ),
)
    cost = let
        function target_cost(x, context_state)
            px, py, vx, vy = x
            my_norm_sqr(vx - context_state[1])
        end
        function control_cost(u)
            ax, ay = u
            my_norm_sqr(ax)
        end
        function collision_cost(x, i)
            cost = map([1:(i - 1); (i + 1):num_players]) do paired_player
                max(0.0, min_distance + 0.1 * min_distance - my_norm(x[Block(i)][1] - x[Block(paired_player)][1]))^3
            end
            total_cost = sum(cost) 
        end
        function cost_for_player(i, xs, us, context_state)
            mean_target = mean(map(xs) do x
                target_cost(x[Block(i)], context_state[Block(i)])
            end)
            control = mean(map(us) do u
                control_cost(u[Block(i)])
            end)
            safe_distance_violation = mean(map(xs) do x
                collision_cost(x, i)
            end)
            # front player does not have collision avoidance responsibility
            collision_avoidance_coefficient = i == 2 ? 0 : collision_avoidance_coefficient
            1.0 * mean_target + 0.1 * control + collision_avoidance_coefficient * safe_distance_violation
        end
        function cost_function(xs, us, context_state)
            num_players = blocksize(xs[1], 1)
            [cost_for_player(i, xs, us, context_state) for i in 1:num_players]
        end
        TrajectoryGameCost(cost_function, GeneralSumCostStructure())
    end
    dynamics = ProductDynamics([dynamics for _ in 1:num_players])
    coupling_constraints = hard_constraints ? 
        shared_collision_avoidance_coupling_constraints(num_players, min_distance) : nothing
    TrajectoryGame(dynamics, cost, environment, coupling_constraints)
end

function merging_game(
    num_players;
    environment,
    min_distance = 1.0,
    hard_constraints = true,
    collision_avoidance_coefficient = 0,
    merging_point = 1.2,
    merging_angle = π/12,
    lane_width = 0.30,
    ego_lane_weight = 5.0,
    opp_lane_weight = 2.0,
    heading_weight = 3.0,
    dynamics = planar_double_integrator(;
        state_bounds = (; lb = [-Inf, -Inf, -0.8, -0.8], ub = [Inf, Inf, 0.8, 0.8]),
        control_bounds = (; lb = [-10, -10], ub = [10, 10]),
    ),
)
    cost = let
        mp = merging_point
        θ_r = merging_angle
        lw = lane_width

        function target_cost(x, context_state)
            my_norm_sqr(x[1:2] - context_state[1:2])
        end
        function control_cost(u)
            my_norm_sqr(u)
        end

        # Ego lane-keeping: smooth blend from ramp centerline to highway right lane
        function ego_lane_cost(x)
            px, py = x[1], x[2]
            blend = (1.0 + tanh(30.0 * (px - mp))) / 2.0
            ramp_y = -lw/2 - (mp - px) * tan(θ_r)
            highway_y = -lw/2
            y_target = (1.0 - blend) * ramp_y + blend * highway_y
            (py - y_target)^2
        end

        # Ego heading alignment: ramp angle → highway direction (0)
        function ego_heading_cost(x)
            px = x[1]
            θ_vehicle = x[4]
            blend = (1.0 + tanh(30.0 * (px - mp))) / 2.0
            θ_target = (1.0 - blend) * θ_r + blend * 0.0
            (θ_vehicle - θ_target)^2
        end

        function collision_cost(x, i)
            cost = map([1:(i - 1); (i + 1):num_players]) do paired_player
                max(0.0, min_distance + 0.0225 - my_norm(x[Block(i)][1:2] - x[Block(paired_player)][1:2]))^3
            end
            sum(cost)
        end

        TimeSeparableTrajectoryGameCost(
            mean,
            GeneralSumCostStructure(),
            1.0,
        ) do x, u, t, θ
            map(1:num_players) do i
                goal = if :cost_parameters in fieldnames(typeof(θ))
                    θ.cost_parameters[Block(i)]
                else
                    θ[Block(i)]
                end
                goal_cost = 1.0 * target_cost(x[Block(i)], goal)
                ctrl_cost = 0.1 * control_cost(u[Block(i)])
                coll_cost = collision_avoidance_coefficient * collision_cost(x, i)

                lane_cost = if i == 1
                    # Ego: follow ramp lane then highway lane + heading alignment
                    ego_lane_weight * ego_lane_cost(x[Block(i)]) +
                    heading_weight * ego_heading_cost(x[Block(i)])
                else
                    # Opponent: stay in target lane + align heading to 0
                    opp_lane_weight * (x[Block(i)][2] - goal[2])^2 +
                    heading_weight * x[Block(i)][4]^2
                end

                goal_cost + ctrl_cost + coll_cost + lane_cost
            end
        end
    end
    dynamics = ProductDynamics([dynamics for _ in 1:num_players])
    coupling_constraints = hard_constraints ?
        shared_collision_avoidance_coupling_constraints(num_players, min_distance) : nothing
    TrajectoryGame(dynamics, cost, environment, coupling_constraints)
end

#====================== dynamics =============================#

# An 1-dim planar double integrator where only state along x-axis is controllable
function one_dim_planar_double_integrator(; dt = 0.1, m = 1, kwargs...)
    dt2 = 0.5 * dt * dt
    # Layout is x := (px, py, vx, vy) and u := (Fx, Fy).
    time_invariant_linear_dynamics(;
        A = [
            1.0 0.0 dt 0.0
            0.0 1.0 0.0 0.0
            0.0 0.0 1.0 0.0
            0.0 0.0 0.0 1.0
        ],
        B = [
            dt2 0.0
            0.0 0.0
            dt 0.0
            0.0 0.0
        ] / m,
        kwargs...,
    )
end
