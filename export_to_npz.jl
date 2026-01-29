#!/usr/bin/env julia
# Export JLD2 data to NPZ format for Python

using JLD2
using NPZ
using BlockArrays

function export_dataset(input_dir::String, output_dir::String)
    println("Loading data from $input_dir...")

    # Load JLD2 files
    trajectories = JLD2.load(joinpath(input_dir, "intersection_dataset.jld2"))["intersection_dataset"]
    goals = JLD2.load(joinpath(input_dir, "goal_dataset.jld2"))["goal_dataset"]

    println("Loaded $(length(trajectories)) episodes")

    # Create output directory
    mkpath(output_dir)

    # Convert and save each episode
    for (i, (traj, goal)) in enumerate(zip(trajectories, goals))
        # traj is a Vector of BlockArrays, each timestep has shape (num_agents * state_dim,)
        # goal is a BlockArray

        n_steps = length(traj)
        num_agents = length(blocksizes(goal, 1))
        state_dim = blocksizes(traj[1], 1)[1]  # state dim per agent

        # Convert trajectory to array: (n_steps, num_agents, state_dim)
        traj_array = zeros(Float32, n_steps, num_agents, state_dim)
        for t in 1:n_steps
            for a in 1:num_agents
                traj_array[t, a, :] = Vector(traj[t][Block(a)])
            end
        end

        # Convert goals to array: (num_agents, 2)
        goal_dim = blocksizes(goal, 1)[1]
        goal_array = zeros(Float32, num_agents, goal_dim)
        for a in 1:num_agents
            goal_array[a, :] = Vector(goal[Block(a)])
        end

        # Save as NPZ
        filename = joinpath(output_dir, "episode_$(lpad(i-1, 5, '0')).npz")
        npzwrite(filename, Dict("trajectory" => traj_array, "goals" => goal_array))

        if i % 100 == 0
            println("  Exported $i / $(length(trajectories)) episodes")
        end
    end

    # Save config
    config = Dict(
        "num_episodes" => length(trajectories),
        "num_agents" => length(blocksizes(goals[1], 1)),
        "n_sim_steps" => length(trajectories[1]),
        "state_dim" => blocksizes(trajectories[1][1], 1)[1],
        "source" => "julia"
    )

    open(joinpath(output_dir, "config.json"), "w") do f
        # Simple JSON writing
        write(f, "{\n")
        for (i, (k, v)) in enumerate(config)
            comma = i < length(config) ? "," : ""
            if v isa String
                write(f, "  \"$k\": \"$v\"$comma\n")
            else
                write(f, "  \"$k\": $v$comma\n")
            end
        end
        write(f, "}\n")
    end

    println("\nExported $(length(trajectories)) episodes to $output_dir")
    println("Each episode saved as episode_XXXXX.npz with:")
    println("  - trajectory: (n_steps, num_agents, state_dim)")
    println("  - goals: (num_agents, goal_dim)")
end

# Run export
if length(ARGS) >= 2
    export_dataset(ARGS[1], ARGS[2])
else
    # Default paths
    export_dataset("data/2Players", "../data/julia_2players")
end
