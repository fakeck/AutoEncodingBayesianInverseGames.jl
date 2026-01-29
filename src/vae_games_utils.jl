#=====================================================

Some utility functions for VAE-differentialbe game

=====================================================#

struct MCP_VAE
    encoder::Any
    decoder::Any
    mcp_game::Any
    dims::Any
    observation_idx::Any
    norm_layer::Any  # normalization layer for decoder output
    stochastic_decoder::Bool  # whether decoder is stochastic
end

@functor MCP_VAE (encoder, decoder)

function load_vae(; root_folder, dataset_size, episode_slicing_interval, stochastic_decoder = false)
    encoder = JLD2.load(root_folder * "encoder.jld2")["encoder"]
    decoder_loaded = JLD2.load(root_folder * "decoder.jld2")["decoder"]
    set_up = construct_training_setup(; dataset_size, episode_slicing_interval)

    # Handle legacy decoder format: reconstruct with proper MyNormLayer
    # Old decoders may have MyNormLayer with only (lw, collision_radius) fields
    # New MyNormLayer has (lw, collision_radius, num_opponents)
    lw = set_up.mcp_game.game.env.roadway.opts.lane_width
    collision_radius = set_up.mcp_game.game.env.radius
    num_player = num_players(set_up.mcp_game.game)
    num_opponents = num_player - 1
    new_norm_layer = MyNormLayer(lw, collision_radius, num_opponents)

    # Rebuild decoder chain with proper norm layer
    decoder = if decoder_loaded isa Flux.Chain
        layers = decoder_loaded.layers
        # Replace the last layer (MyNormLayer) with the new one
        if length(layers) >= 1
            new_layers = (layers[1:end-1]..., new_norm_layer)
            Flux.Chain(new_layers...)
        else
            decoder_loaded
        end
    else
        decoder_loaded
    end

    vae = setup_mcp_vae(set_up; encoder, decoder, stochastic_decoder)
    Flux.testmode!(vae)
    (; vae, set_up)
end

function visualize_vae_inference!(axis, extra_viz; vae_samples, sample_mean1, sample_mean2, weight1, weight2)
    if isnothing(extra_viz.VAE_samples)
        extra_viz.VAE_samples = Makie.Observable(vae_samples)
        num_samples = (extra_viz.VAE_samples[] |> size)[2]
        for ii in 1:num_samples
            sample = Makie.@lift Makie.Point2f($(extra_viz.VAE_samples)[:,ii])
            Makie.scatter!(axis, sample; color = (:blue, 0.02), markersize = 10)
        end
    else
        extra_viz.VAE_samples[] = vae_samples
    end

    weights = [weight1, weight2] # TODO: real-time transparency
    if isnothing(extra_viz.goal_estimates)
        extra_viz.goal_estimates = Makie.Observable([sample_mean1 |> vec, sample_mean2 |> vec])
        for ii in 1:2
            sample_mean = Makie.@lift Makie.Point2f($(extra_viz.goal_estimates)[ii])
            Makie.scatter!(axis, sample_mean; color = (:green), markersize = 20, marker = :star4)
        end
    else
        extra_viz.goal_estimates[] = [sample_mean1 |> vec, sample_mean2 |> vec]
    end
end

# extract a prior distribution from VAE samples
function prior_belief_from_vae(vae; number_of_hypotheses, system_state, ll, lw, rng, visualization, plot=true, extra_viz = nothing)
    # version 1: heuristic belief extraction
    prior_latent_samples = sample_latent_space(vae; rng, num_samples = 1000)
    num_samples_left_turn = sum(prior_latent_samples[1, :] .>= lw/2.5)
    mean_samples_left_turn = mean(prior_latent_samples[:, prior_latent_samples[1, :] .>= lw/2]; dims = 2)
    num_samples_straight = sum(prior_latent_samples[1, :] .<= 0)
    mean_samples_straight = mean(prior_latent_samples[:, prior_latent_samples[1, :] .<= 0]; dims = 2)
    weight1 = num_samples_left_turn / (num_samples_left_turn + num_samples_straight)
    weight2 = num_samples_straight / (num_samples_left_turn + num_samples_straight)
    if plot
        visualize_vae_inference!(visualization.environment_axis, extra_viz; vae_samples = prior_latent_samples, 
            sample_mean1 = mean_samples_left_turn, sample_mean2 = mean_samples_straight, weight1, weight2)
    end
    belief = [
        (;
            weight= ii == 1 ? weight1 : weight2,
            state=system_state,
            # cost_parameters=ii == 1 ? mortar([[lw/4, ll/4], [(3/2)*(lw/2), -lw/4]]) : mortar([[lw/4, ll/4], [-lw/4, -(3/2)*(lw/2)]]),
            cost_parameters=ii == 1 ? mortar([[lw/4, ll/4], [mean_samples_left_turn[1], mean_samples_left_turn[2]]]) : mortar([[lw/4, ll/4], [mean_samples_straight[1], mean_samples_straight[2]]]),
            dynamics_parameters=nothing,
        ) for ii in 1:number_of_hypotheses
    ]


    # # version 2: K-means belief extraction
    # θ = sample_latent_space(vae; rng, num_samples = 1000)
    # C = kmeans(θ, 2;)
    # weight1 = round(C.counts[1] / sum(C.counts), digits=4)
    # weight2 = round(C.counts[2] / sum(C.counts), digits=4)        
    # Makie.scatter!(visualization.environment_axis, C.centers[1, 1], C.centers[2, 1])
    # Makie.scatter!(visualization.environment_axis, C.centers[1, 2], C.centers[2, 2])
    
    # println("kmeans 1: ", C.centers[:,1], " belief: ", weight1)
    # println("kmeans 2: ", C.centers[:, 2], " belief: ", weight2)

    # belief = [
    #     (;
    #         weight= ii == 1 ? weight1 : weight2,
    #         state=system_state,
    #         # cost_parameters=ii == 1 ? mortar([[lw/4, ll/4], [(3/2)*(lw/2), -lw/4]]) : mortar([[lw/4, ll/4], [-lw/4, -(3/2)*(lw/2)]]),
    #         cost_parameters=ii == 1 ? mortar([[lw/4, ll/4], C.centers[:, 1]]) : mortar([[lw/4, ll/4], C.centers[:, 2]]),
    #         dynamics_parameters=nothing,
    #     ) for ii in 1:number_of_hypotheses
    # ]   
end
             
# extract a posterior distribution from VAE samples
function posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, ll, lw, rng, xs_observation, visualization, extra_viz = nothing, plot=true)
    
    information_vector = mapreduce(vcat, 1:length(xs_observation)) do ii
        reduce(vcat, xs_observation[ii])
    end
    μ_training = set_up.μ_training
    σ_training = set_up.σ_training
    # normalization
    information_vector = (information_vector .- μ_training) ./ (σ_training .+ 1e-5)
    θ, d, z = sample_from_posterior_latent_space(vae, information_vector; rng, num_samples = 1000)
    
    # version 1: using heuristic to get belief
    # num_samples_left_turn = sum(θ[1, :] .>= lw/2)
    # mean_samples_left_turn = mean(θ[:, θ[1, :] .>= lw/2]; dims = 2)
    # num_samples_straight = sum(θ[1, :] .<= 0)
    # mean_samples_straight = mean(θ[:, θ[1, :] .<= 0]; dims = 2)
    # weight1 = num_samples_left_turn / (num_samples_left_turn + num_samples_straight)
    # weight2 = num_samples_straight / (num_samples_left_turn + num_samples_straight)
    # Makie.scatter!(visualization.environment_axis, mean_samples_left_turn[1], mean_samples_left_turn[2])
    # Makie.scatter!(visualization.environment_axis, mean_samples_straight[1], mean_samples_straight[2])
    # println("heuristic left: ", mean_samples_left_turn, " belief: ", weight1)
    # println("heuristic straight: ", mean_samples_straight, " belief: ", weight2) 
    # belief = [
    #     (;
    #         weight= ii == 1 ? weight1 : weight2,
    #         state=system_state,
    #         # cost_parameters=ii == 1 ? mortar([[lw/4, ll/4], [(3/2)*(lw/2), -lw/4]]) : mortar([[lw/4, ll/4], [-lw/4, -(3/2)*(lw/2)]]),
    #         cost_parameters=ii == 1 ? mortar([[lw/4, ll/4], [mean_samples_left_turn[1], mean_samples_left_turn[2]]]) : mortar([[lw/4, ll/4], [mean_samples_straight[1], mean_samples_straight[2]]]),
    #         dynamics_parameters=nothing,
    #     ) for ii in 1:number_of_hypotheses
    # ]


    # version 2: using K-means to get belief
    C = kmeans(θ, 2;)
    weight1 = round(C.counts[1] / sum(C.counts), digits=4)
    weight2 = round(C.counts[2] / sum(C.counts), digits=4)
    if plot      
        visualize_vae_inference!(visualization.environment_axis, extra_viz; vae_samples = θ, 
            sample_mean1 = C.centers[:,1], sample_mean2 = C.centers[:,2], weight1, weight2)
        # Makie.scatter!(visualization.environment_axis, C.centers[1, 1], C.centers[2, 1])
        # Makie.scatter!(visualization.environment_axis, C.centers[1, 2], C.centers[2, 2])
    end
    println("kmeans 1: ", C.centers[:,1], " belief: ", weight1)
    println("kmeans 2: ", C.centers[:, 2], " belief: ", weight2)

    belief = [
        (;
            weight= ii == 1 ? weight1 : weight2,
            state=system_state,
            # cost_parameters=ii == 1 ? mortar([[lw/4, ll/4], [(3/2)*(lw/2), -lw/4]]) : mortar([[lw/4, ll/4], [-lw/4, -(3/2)*(lw/2)]]),
            cost_parameters=ii == 1 ? mortar([[lw/4, ll/4], C.centers[:, 1]]) : mortar([[lw/4, ll/4], C.centers[:, 2]]),
            dynamics_parameters=nothing,
        ) for ii in 1:number_of_hypotheses
    ]    
end

function sample_goal_from_vae_prior(vae; system_state, num_player, number_of_hypotheses = 2, ll, lw, ego_agent_id, 
        ego_ego = goal[Block(ego_agent_id)], rng, visualization)
    prior_belief = prior_belief_from_vae(vae; number_of_hypotheses, system_state, ll, lw, rng, visualization, plot=false)
    cost_parameters = [prior_belief[1].cost_parameters, prior_belief[2].cost_parameters]
    weights = [prior_belief[1].weight, prior_belief[2].weight]
    goal_estimation = cost_parameters[rand(rng, Distributions.Categorical(weights))]
    Makie.scatter!(visualization.environment_axis, goal_estimation[Block(2)][1], goal_estimation[Block(2)][2])
    goal_estimation
end

function sample_goal_from_vae_posterior(vae; set_up, number_of_hypotheses = 2, system_state, ll, lw, rng, xs_observation, visualization)
    posterior_belief = posterior_belief_from_vae(vae; set_up, number_of_hypotheses, system_state, 
        ll, lw, rng, xs_observation, visualization, plot = false)
    cost_parameters = [posterior_belief[1].cost_parameters, posterior_belief[2].cost_parameters]
    weights = [posterior_belief[1].weight, posterior_belief[2].weight]
    max_weight, max_weight_idx = findmax(weights)
    goal_estimation = cost_parameters[max_weight_idx]
    Makie.scatter!(visualization.environment_axis, goal_estimation[Block(2)][1], goal_estimation[Block(2)][2])
    goal_estimation
end

function plot_comparison_two_distributions(dataset1, dataset2)
    fig = Makie.Figure(resolution = (2000, 800), fontsize = 35)
    colors = [colorant"rgba(105, 105, 105, 0.008)", colorant"rgba(254, 38, 37, 0.008)"]
    ax1 = Axis(fig[1, 1], title=" ground truth vs. VAE-inferred objective distributions", 
        xlabel = "objective: x", ylabel = "objective: y", spinewidth=3)
    Makie.scatter!(ax1, dataset1[1, :], dataset1[2, :], color = colors[1], strokewidth = 5, 
        strokecolor = colorant"rgba(105, 105, 105, 1.0)", label = "ground truth")
    Makie.scatter!(ax1, dataset2[1, :], dataset2[2, :], color = colors[2], strokewidth = 5, 
        strokecolor = colorant"rgba(254, 38, 37, 1.0)", label = "ours")
    Makie.axislegend(ax1, position = :lt)

    ax2 = Axis(fig[1, 2], title="VAE-inferred objective heatmap",
        xlabel = "objective: x", ylabel = "objective: y", spinewidth=3)
    counts = fit(Histogram, (dataset2[1,:] |> vec, dataset2[2,:] |> vec), nbins = 10)
    heatmap!(ax2, counts, colorrange = (0, maximum(counts.weights)))
    # Makie.ylims!(ax1, 0, 0.12)
    fig
end

function sample_from_posterior_latent_space(model::MCP_VAE, observation; set_up = nothing, rng = nothing, num_samples = 20_000)
    """
    Given observed trajectories, sample extensively from the posterior latent distribution p(z | x) and map the samples to game objectives
    For stochastic decoder: samples from p(θ | z) where z ~ q(z | x)
    For deterministic decoder: deterministically maps z to θ
    """
    if !isnothing(set_up)
        rng = set_up.rng
    end
    d_encoder = model.encoder(observation)
    ϵ_z = rand(rng, Distributions.Normal(), model.dims.dim_z, num_samples) # noise samples for latent
    z = d_encoder.μ .+ d_encoder.Σ_diag .* ϵ_z # latent space samples

    if model.stochastic_decoder
        # Stochastic decoder: sample from p(θ | z)
        d_decoder = model.decoder(z)
        ϵ_θ = rand(rng, Distributions.Normal(), model.dims.dim_game_objective, num_samples)
        θ_raw = d_decoder.μ .+ d_decoder.Σ_diag .* ϵ_θ
        θ = model.norm_layer(θ_raw)
    else
        # Deterministic decoder
        θ = model.decoder(z)
    end
    (; θ, d=d_encoder, z)
end

function reset_solver!(receding_horizon_strategy, goal)
    receding_horizon_strategy.last_solution = nothing
    receding_horizon_strategy.solution_status = nothing
    receding_horizon_strategy.context_state = goal
end

function sample_latent_space(vae, setup = nothing; rng = nothing, num_samples = 10000)
    """
    Sample extensively from the prior latent space p(z) and then decode
    For stochastic decoder: samples from p(θ | z) where z ~ p(z) = N(0, I)
    For deterministic decoder: deterministically maps z to θ
    """
    if !isnothing(setup)
        rng = setup.rng
    end
    z = rand(rng, Distributions.MultivariateNormal(zeros(vae.dims.dim_z), LinearAlgebra.I(vae.dims.dim_z)), num_samples)
    z = reshape(z, vae.dims.dim_z, :)

    if vae.stochastic_decoder
        # Stochastic decoder: sample from p(θ | z)
        d_decoder = vae.decoder(z)
        ϵ_θ = rand(rng, Distributions.Normal(), vae.dims.dim_game_objective, num_samples)
        θ_raw = d_decoder.μ .+ d_decoder.Σ_diag .* ϵ_θ
        θ = vae.norm_layer(θ_raw)
    else
        # Deterministic decoder
        θ = vae.decoder(z)
    end
    θ
end

#============================ debug & evaluation ==============================#

function undo_data_normalization(data, normalization_params)
    μ = normalization_params.μ
    σ = normalization_params.σ
    data .* (σ .+ 1e-5) .+ μ
end

#============================ Uncertainty Calibration ==============================#

"""
    CalibrationResult

Stores results from calibration evaluation including ECE, MCE, and bin statistics.
"""
struct CalibrationResult
    ece::Float64                    # Expected Calibration Error
    mce::Float64                    # Maximum Calibration Error
    bin_confidences::Vector{Float64}
    bin_accuracies::Vector{Float64}
    bin_counts::Vector{Int}
    num_bins::Int
end

"""
    compute_ece(confidences, accuracies; num_bins=10)

Compute Expected Calibration Error (ECE) for belief/probability estimates.

# Arguments
- `confidences`: Vector of predicted confidences/probabilities (e.g., belief weights)
- `accuracies`: Vector of binary outcomes (1 if prediction was correct, 0 otherwise)
- `num_bins`: Number of bins for calibration (default: 10)

# Returns
- CalibrationResult with ECE, MCE, and bin statistics
"""
function compute_ece(confidences::Vector{Float64}, accuracies::Vector{Bool}; num_bins::Int=10)
    n = length(confidences)
    @assert n == length(accuracies) "Confidences and accuracies must have same length"

    bin_boundaries = range(0.0, 1.0, length=num_bins+1)
    bin_confidences = zeros(num_bins)
    bin_accuracies = zeros(num_bins)
    bin_counts = zeros(Int, num_bins)

    for (conf, acc) in zip(confidences, accuracies)
        # Find which bin this sample belongs to
        bin_idx = min(Int(floor(conf * num_bins)) + 1, num_bins)
        bin_confidences[bin_idx] += conf
        bin_accuracies[bin_idx] += acc ? 1.0 : 0.0
        bin_counts[bin_idx] += 1
    end

    # Compute average confidence and accuracy per bin
    for i in 1:num_bins
        if bin_counts[i] > 0
            bin_confidences[i] /= bin_counts[i]
            bin_accuracies[i] /= bin_counts[i]
        end
    end

    # Compute ECE (weighted average of |accuracy - confidence| per bin)
    ece = 0.0
    mce = 0.0
    for i in 1:num_bins
        if bin_counts[i] > 0
            gap = abs(bin_accuracies[i] - bin_confidences[i])
            ece += (bin_counts[i] / n) * gap
            mce = max(mce, gap)
        end
    end

    CalibrationResult(ece, mce, bin_confidences, bin_accuracies, bin_counts, num_bins)
end

"""
    compute_goal_prediction_calibration(vae, validation_data, set_up; num_bins=10, threshold=0.15)

Evaluate calibration of goal predictions from the VAE.

For each validation sample:
1. Get posterior belief weights from VAE (e.g., P(left turn) vs P(straight))
2. Check if the highest-confidence prediction matches ground truth
3. Compute ECE over all samples

# Arguments
- `vae`: Trained MCP_VAE model
- `validation_data`: Validation dataset with observations and ground truth goals
- `set_up`: Training setup containing normalization parameters
- `num_bins`: Number of bins for ECE computation
- `threshold`: Distance threshold for determining correct prediction (in goal space)

# Returns
- CalibrationResult
"""
function compute_goal_prediction_calibration(vae, validation_data, set_up;
        num_bins::Int=10, threshold::Float64=0.15, rng=nothing)

    rng = isnothing(rng) ? set_up.rng : rng
    lw = set_up.mcp_game.game.env.roadway.opts.lane_width

    confidences = Float64[]
    accuracies = Bool[]

    n_samples = size(validation_data.observations, 2)

    for i in 1:n_samples
        observation = validation_data.observations[:, i:i]
        gt_goal = validation_data.gt_goals[i]

        # Sample from posterior
        θ_samples, _, _ = sample_from_posterior_latent_space(vae, observation; rng, num_samples=500)

        # Cluster into modes (left turn vs straight) using heuristic
        # Left turn: x >= lw/2, Straight: x <= 0
        n_left = sum(θ_samples[1, :] .>= lw/2)
        n_straight = sum(θ_samples[1, :] .<= 0)
        total = n_left + n_straight

        if total == 0
            continue  # Skip samples that don't fall into either category
        end

        # Get confidence of predicted mode
        if n_left >= n_straight
            confidence = n_left / total
            # Check if ground truth is left turn (x >= lw/2)
            is_correct = gt_goal[Block(2)][1] >= lw/2.5
        else
            confidence = n_straight / total
            # Check if ground truth is straight (x <= 0)
            is_correct = gt_goal[Block(2)][1] <= 0
        end

        push!(confidences, confidence)
        push!(accuracies, is_correct)
    end

    compute_ece(confidences, accuracies; num_bins)
end

"""
    TemperatureScaling

Learnable temperature parameter for calibrating VAE encoder variance.
"""
mutable struct TemperatureScaling
    temperature::Float64
end

TemperatureScaling() = TemperatureScaling(1.0)

"""
    calibrate_temperature!(temp_scaling, vae, validation_data, set_up;
                          max_iters=100, lr=0.01, patience=10)

Learn optimal temperature for calibrating encoder variance using NLL minimization.

The temperature scales the encoder variance: calibrated_Σ = Σ / T

# Arguments
- `temp_scaling`: TemperatureScaling object to update
- `vae`: Trained MCP_VAE model
- `validation_data`: Validation dataset
- `set_up`: Training setup
- `max_iters`: Maximum optimization iterations
- `lr`: Learning rate for temperature optimization
- `patience`: Early stopping patience

# Returns
- Optimal temperature value
"""
function calibrate_temperature!(temp_scaling::TemperatureScaling, vae, validation_data, set_up;
        max_iters::Int=100, lr::Float64=0.01, patience::Int=10)

    rng = set_up.rng
    best_nll = Inf
    best_temp = 1.0
    no_improve_count = 0

    for iter in 1:max_iters
        # Compute NLL with current temperature
        nll = compute_calibrated_nll(vae, validation_data, temp_scaling.temperature, set_up)

        if nll < best_nll
            best_nll = nll
            best_temp = temp_scaling.temperature
            no_improve_count = 0
        else
            no_improve_count += 1
        end

        if no_improve_count >= patience
            break
        end

        # Numerical gradient for temperature
        ϵ = 0.01
        nll_plus = compute_calibrated_nll(vae, validation_data, temp_scaling.temperature + ϵ, set_up)
        nll_minus = compute_calibrated_nll(vae, validation_data, temp_scaling.temperature - ϵ, set_up)
        grad = (nll_plus - nll_minus) / (2ϵ)

        # Update temperature (constrained to be positive)
        temp_scaling.temperature = max(0.1, temp_scaling.temperature - lr * grad)

        if iter % 20 == 0
            @info "Temperature calibration iter $iter: T=$(round(temp_scaling.temperature, digits=3)), NLL=$(round(nll, digits=4))"
        end
    end

    temp_scaling.temperature = best_temp
    @info "Optimal temperature: $(round(best_temp, digits=3))"
    best_temp
end

"""
    compute_calibrated_nll(vae, data, temperature, set_up)

Compute negative log-likelihood with temperature-scaled encoder variance.
"""
function compute_calibrated_nll(vae, data, temperature::Float64, set_up)
    rng = set_up.rng
    μ_training = set_up.μ_training
    σ_training = set_up.σ_training

    total_nll = 0.0
    n_samples = size(data.observations, 2)

    for i in 1:n_samples
        observation = data.observations[:, i:i]

        # Get encoder distribution
        d_encoder = vae.encoder(observation)

        # Apply temperature scaling to variance
        scaled_Σ = d_encoder.Σ_diag ./ temperature

        # Sample from scaled distribution
        ϵ = rand(rng, Distributions.Normal(), vae.dims.dim_z, 1)
        z = d_encoder.μ .+ sqrt.(scaled_Σ) .* ϵ

        # Compute reconstruction
        if vae.stochastic_decoder
            d_decoder = vae.decoder(z)
            objectives = vae.norm_layer(d_decoder.μ)
        else
            objectives = vae.decoder(z)
        end

        # NLL contribution (simplified - using MSE as proxy)
        # In a full implementation, this would use the proper likelihood
        total_nll += sum((objectives .- data.gt_goals[i][Block(2)]).^2)
    end

    total_nll / n_samples
end

"""
    sample_calibrated_posterior(vae, observation, temp_scaling; set_up, rng, num_samples=1000)

Sample from the posterior with temperature-calibrated encoder variance.
"""
function sample_calibrated_posterior(vae, observation, temp_scaling::TemperatureScaling;
        set_up=nothing, rng=nothing, num_samples::Int=1000)

    if !isnothing(set_up)
        rng = set_up.rng
    end

    d_encoder = vae.encoder(observation)

    # Apply temperature scaling
    scaled_Σ = d_encoder.Σ_diag ./ temp_scaling.temperature

    ϵ_z = rand(rng, Distributions.Normal(), vae.dims.dim_z, num_samples)
    z = d_encoder.μ .+ sqrt.(scaled_Σ) .* ϵ_z

    if vae.stochastic_decoder
        d_decoder = vae.decoder(z)
        ϵ_θ = rand(rng, Distributions.Normal(), vae.dims.dim_game_objective, num_samples)
        θ_raw = d_decoder.μ .+ d_decoder.Σ_diag .* ϵ_θ
        θ = vae.norm_layer(θ_raw)
    else
        θ = vae.decoder(z)
    end

    (; θ, d=d_encoder, z)
end

"""
    plot_reliability_diagram(calibration_result; title="Reliability Diagram")

Create a reliability diagram showing calibration quality.

# Arguments
- `calibration_result`: CalibrationResult from compute_ece

# Returns
- Makie Figure with reliability diagram
"""
function plot_reliability_diagram(calibration_result::CalibrationResult; title::String="Reliability Diagram")
    fig = Makie.Figure(size=(800, 600), fontsize=20)
    ax = Makie.Axis(fig[1, 1],
        title=title * " (ECE=$(round(calibration_result.ece, digits=3)))",
        xlabel="Mean Predicted Confidence",
        ylabel="Fraction of Correct Predictions",
        aspect=1
    )

    # Plot perfect calibration line
    Makie.lines!(ax, [0, 1], [0, 1], color=:gray, linestyle=:dash, linewidth=2, label="Perfect calibration")

    # Filter bins with samples
    valid_bins = calibration_result.bin_counts .> 0
    if sum(valid_bins) > 0
        confs = calibration_result.bin_confidences[valid_bins]
        accs = calibration_result.bin_accuracies[valid_bins]
        counts = calibration_result.bin_counts[valid_bins]

        # Normalize counts for marker sizing
        max_count = maximum(counts)
        sizes = 10 .+ 30 .* (counts ./ max_count)

        # Plot calibration curve
        Makie.scatter!(ax, confs, accs, markersize=sizes, color=:blue, label="Model")
        Makie.lines!(ax, confs, accs, color=:blue, linewidth=2)

        # Shade gap regions (calibration error)
        for (c, a) in zip(confs, accs)
            Makie.lines!(ax, [c, c], [c, a], color=(:red, 0.5), linewidth=3)
        end
    end

    Makie.xlims!(ax, 0, 1)
    Makie.ylims!(ax, 0, 1)
    Makie.axislegend(ax, position=:lt)

    fig
end

"""
    evaluate_calibration_before_after(vae, validation_data, set_up, temp_scaling; num_bins=10)

Compare calibration before and after temperature scaling.

# Returns
- (before_calibration, after_calibration) CalibrationResults
"""
function evaluate_calibration_before_after(vae, validation_data, set_up, temp_scaling::TemperatureScaling;
        num_bins::Int=10, threshold::Float64=0.15)

    rng = set_up.rng
    lw = set_up.mcp_game.game.env.roadway.opts.lane_width

    confidences_before = Float64[]
    confidences_after = Float64[]
    accuracies = Bool[]

    n_samples = size(validation_data.observations, 2)

    for i in 1:n_samples
        observation = validation_data.observations[:, i:i]
        gt_goal = validation_data.gt_goals[i]

        # Sample from uncalibrated posterior
        θ_before, _, _ = sample_from_posterior_latent_space(vae, observation; rng, num_samples=500)

        # Sample from calibrated posterior
        result_after = sample_calibrated_posterior(vae, observation, temp_scaling; rng, num_samples=500)
        θ_after = result_after.θ

        # Compute confidences (before)
        n_left_before = sum(θ_before[1, :] .>= lw/2)
        n_straight_before = sum(θ_before[1, :] .<= 0)
        total_before = n_left_before + n_straight_before

        # Compute confidences (after)
        n_left_after = sum(θ_after[1, :] .>= lw/2)
        n_straight_after = sum(θ_after[1, :] .<= 0)
        total_after = n_left_after + n_straight_after

        if total_before == 0 || total_after == 0
            continue
        end

        # Get confidence and accuracy
        if n_left_before >= n_straight_before
            conf_before = n_left_before / total_before
            conf_after = n_left_after / total_after
            is_correct = gt_goal[Block(2)][1] >= lw/2.5
        else
            conf_before = n_straight_before / total_before
            conf_after = n_straight_after / total_after
            is_correct = gt_goal[Block(2)][1] <= 0
        end

        push!(confidences_before, conf_before)
        push!(confidences_after, conf_after)
        push!(accuracies, is_correct)
    end

    before_result = compute_ece(confidences_before, accuracies; num_bins)
    after_result = compute_ece(confidences_after, accuracies; num_bins)

    @info "Calibration comparison:"
    @info "  Before: ECE=$(round(before_result.ece, digits=4)), MCE=$(round(before_result.mce, digits=4))"
    @info "  After:  ECE=$(round(after_result.ece, digits=4)), MCE=$(round(after_result.mce, digits=4))"

    (before_result, after_result)
end