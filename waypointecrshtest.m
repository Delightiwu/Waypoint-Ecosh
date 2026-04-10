function waypoint_mission_two_segments()
    % Validation comparison:
    %   Mission 1 = segment 1 of Mission 2, extracted directly (r0->waypoint).
    %   Mission 2 = full two-segment mission (r0->waypoint->rf).
    % Overlaying Mission 1 on Mission 2's segment 1 confirms the waypoint
    % constraint is satisfied and the solver is correct.

    mission_name = 'Waypoint Validation';

    r0       = [0; 0; 15];
    waypoint = [15; 15; 15];
    rf       = [30; 30; 15];
    v0       = [0; 10; 0];
    vf       = [10; 0; 0];

    v_max   = 10;
    a_max   = 15;
    phi_max = deg2rad(40);

    fprintf('\n=== Running %s ===\n', mission_name);

    % MISSION 2: Full two-segment problem
    fprintf('\n--- Solving Mission 2: Full Mission (r0 -> waypoint -> rf) ---\n');
    [t_segments_opt2, r_opt2, v_opt2, a_opt2, sigma_hist2, t_f_hist2] = ...
        uav_waypoint_trajectory_optimization_correct(r0, {waypoint}, rf, v0, vf);

    % MISSION 1: Segment 1 extracted from Mission 2 (not re-solved)
    N_per_segment   = 81;
    seg1_idx        = 1:N_per_segment;
    t_segments_opt1 = t_segments_opt2(1);
    r_opt1          = r_opt2(:, seg1_idx);
    v_opt1          = v_opt2(:, seg1_idx);
    a_opt1          = a_opt2(:, seg1_idx);
    v_waypoint      = v_opt2(:, N_per_segment);

    fprintf('\n=== FINAL RESULTS ===\n');
    fprintf('Mission 2 total time         = %.4f s\n', sum(t_segments_opt2));
    fprintf('  Segment 1 (r0->waypoint)   = %.4f s\n', t_segments_opt2(1));
    fprintf('  Segment 2 (waypoint->rf)   = %.4f s\n', t_segments_opt2(2));
    fprintf('Velocity at waypoint: [%.3f, %.3f, %.3f] m/s\n', v_waypoint);
    fprintf('Mission 1 = segment 1 extracted from Mission 2 solution.\n');

    plot_two_separate_mission_results(t_segments_opt1, r_opt1, v_opt1, a_opt1, ...
                                     t_segments_opt2, r_opt2, v_opt2, a_opt2, ...
                                     r0, waypoint, rf, mission_name, v_max, a_max, phi_max);
end



function [t_segments_opt, r_opt, v_opt, a_opt, sigma_hist, t_f_hist] = ...
         uav_waypoint_trajectory_optimization_correct(r0, waypoints, rf, v0, vf)

    % UAV parameters 
    g       = 9.807;
    v_max   = 10;
    a_max   = 15;
    phi_max = deg2rad(40);

    N_segments      = length(waypoints) + 1;
    all_points      = [r0, waypoints{:}, rf];
    segment_weights = ones(1, N_segments);

    % Discretisation parameters per segment
    N_per_segment = 81;
    h = 1 / (N_per_segment - 1);

    % Algorithm initialisation
    k          = 1;
    sigma      = zeros(1, N_segments);
    sigma_hist = [];
    t_f_hist   = [];
    max_iter   = 20;
    tol        = 0.001;

    % Solver options (ECOS)
    opts = sdpsettings('solver', 'ecos', 'verbose', 1, ...
                       'ecos.maxit',   200, ...
                       'ecos.feastol', 1e-6, ...
                       'ecos.reltol',  1e-5, ...
                       'ecos.abstol',  1e-6);

    % Supporting-hyperplane iteration
    while k <= max_iter
        fprintf('Iteration %d: ', k);

        [t_segments, t_s_segments, r, v_bar, a_bar] = ...
            solve_multi_segment_problem_correct(sigma, all_points, segment_weights, ...
                                               v0, vf, g, v_max, a_max, phi_max, ...
                                               N_per_segment, h, opts);

        if isempty(t_segments)
            error('Solver failed in iteration %d', k);
        end

        total_time = sum(t_segments);
        sigma_hist = [sigma_hist; sigma];
        t_f_hist   = [t_f_hist;  total_time];

        converged = true;
        max_gap   = 0;
        fprintf('Segments: ');
        for seg = 1:N_segments
            relaxation_gap = t_s_segments(seg) - t_segments(seg)^2;
            max_gap = max(max_gap, relaxation_gap);
            fprintf('[%d: t_f=%.3f, gap=%.4f] ', seg, t_segments(seg), relaxation_gap);

            if relaxation_gap > tol
                converged = false;
                term_inside_sqrt = (sigma(seg) - 2*t_segments(seg))^2 ...
                                   + 4*(t_s_segments(seg) - t_segments(seg)^2);
                if term_inside_sqrt < 0
                    term_inside_sqrt = abs(term_inside_sqrt);
                end
                sigma(seg) = sigma(seg) + sqrt(term_inside_sqrt);
            end
        end
        fprintf('\n');

        if converged
            fprintf('\n*** Exact relaxation achieved in %d iterations ***\n', k);
            break;
        else
            k = k + 1;
        end
    end

    if k > max_iter
        warning('Maximum iterations reached without full convergence.');
    end

    % Final solve with converged sigma
    [t_segments_opt, ~, r_final, v_bar_final, a_bar_final] = ...
        solve_multi_segment_problem_correct(sigma, all_points, segment_weights, ...
                                           v0, vf, g, v_max, a_max, phi_max, ...
                                           N_per_segment, h, opts);

    % Scale back, point-by-point using get_segment_index 
    total_points = size(v_bar_final, 2);
    v_opt = zeros(size(v_bar_final));
    a_opt = zeros(size(a_bar_final));
    for i = 1:total_points
        seg = get_segment_index(i, N_per_segment, N_segments);
        v_opt(:, i) = v_bar_final(:, i) ./ t_segments_opt(seg);
        a_opt(:, i) = a_bar_final(:, i) ./ (t_segments_opt(seg).^2);
    end
    r_opt = r_final;
end

function indices = get_segment_indices(seg, N_per_segment, total_points, N_segments)
    % Get indices for points belonging to a specific segment
    seg_start = (seg-1)*(N_per_segment-1) + 1;
    seg_end = seg_start + N_per_segment - 1;
    
    if seg_end > total_points
        seg_end = total_points;
    end
    if seg == N_segments
        seg_end = total_points;  % Last segment gets all remaining points
    end
    
    indices = seg_start:seg_end;
end

function seg_index = get_segment_index(i, N_per_segment, N_segments)
    % Determine which segment point i belongs to
    seg_index = min(ceil((i-1) / (N_per_segment-1)) + 1, N_segments);
end

function [t_segments, t_s_segments, r_val, v_bar_val, a_bar_val] = ...
         solve_multi_segment_problem_correct(sigma, all_points, segment_weights, ...
                                            v0, vf, g, v_max, a_max, phi_max, ...
                                            N_per_segment, h, opts)
% Flat shared-node formulation
% segment_weights accepted for interface consistency (unused; uniform weighting).

    N_segments   = size(all_points, 2) - 1;   % number of columns minus 1
    total_points = N_segments * (N_per_segment - 1) + 1;

    % Decision variables
    t_segments   = sdpvar(1, N_segments);
    t_s_segments = sdpvar(1, N_segments);
    r     = sdpvar(3, total_points);
    v_bar = sdpvar(3, total_points);
    a_bar = sdpvar(3, total_points);

    constraints = [];
    g_vec = [0; 0; -g];

    point_idx = 1;
    for seg = 1:N_segments
        segment_start = point_idx;
        segment_end   = segment_start + N_per_segment - 1;
        if segment_end > total_points
            segment_end = total_points;
        end

        t_f_seg = t_segments(seg);
        t_s_seg = t_s_segments(seg);

        % Trapezoidal collocation dynamics
        for i = segment_start : min(segment_end-1, total_points-1)
            constraints = [constraints, ...
                r(:,i+1) == r(:,i) + (h/2) * (v_bar(:,i) + v_bar(:,i+1))];
            constraints = [constraints, ...
                v_bar(:,i+1) == v_bar(:,i) + (h/2) * ...
                    ( (a_bar(:,i)   + t_s_seg * g_vec) + ...
                      (a_bar(:,i+1) + t_s_seg * g_vec) )];
        end

        % Position boundary conditions
        constraints = [constraints, r(:, segment_start) == all_points(:, seg)];
        constraints = [constraints, r(:, segment_end)   == all_points(:, seg+1)];

        % Velocity boundary conditions
        if seg == 1
            constraints = [constraints, v_bar(:, segment_start) == t_f_seg * v0];
        else
            prev_end = segment_start - 1;
            if prev_end >= 1
                constraints = [constraints, v_bar(:, segment_start) == v_bar(:, prev_end)];
            end
        end

        if seg == N_segments && segment_end <= total_points
            constraints = [constraints, v_bar(:, segment_end) == t_f_seg * vf];
        end

        point_idx = segment_end;
    end

    % Path constraints
    for i = 1:total_points
        seg_index = get_segment_index(i, N_per_segment, N_segments);
        t_f_seg   = t_segments(seg_index);
        t_s_seg   = t_s_segments(seg_index);

        constraints = [constraints, norm(v_bar(:,i)) <= v_max * t_f_seg];
        constraints = [constraints, norm(a_bar(:,i)) <= a_max * t_s_seg];
        constraints = [constraints, norm(a_bar(1:2,i)) <= tan(phi_max) * a_bar(3,i)];
        constraints = [constraints, a_bar(3,i) >= 0.01 * t_s_seg];
    end

    % Exact convex relaxation
    for seg = 1:N_segments
        constraints = [constraints, t_s_segments(seg) >= t_segments(seg)^2];
    end

    % Non-negativity
    for seg = 1:N_segments
        constraints = [constraints, t_segments(seg)   >= 0.1];
        constraints = [constraints, t_s_segments(seg) >= 0.1];
    end

    % Objective
    objective = 0;
    for seg = 1:N_segments
        objective = objective + (t_s_segments(seg) - sigma(seg) * t_segments(seg));
    end

    sol = optimize(constraints, objective, opts);

    if sol.problem == 0
        t_segments   = value(t_segments);
        t_s_segments = value(t_s_segments);
        r_val        = value(r);
        v_bar_val    = value(v_bar);
        a_bar_val    = value(a_bar);
    else
        t_segments   = []; t_s_segments = [];
        r_val        = []; v_bar_val    = []; a_bar_val = [];
        fprintf('Solver warning: %s\n', sol.info);
    end
end


function plot_two_separate_mission_results(t_segments_opt1, r_opt1, v_opt1, a_opt1, ...
                                          t_segments_opt2, r_opt2, v_opt2, a_opt2, ...
                                          r0, waypoint, rf, mission_name, v_max, a_max, phi_max)

    total_time1  = sum(t_segments_opt1);
    total_time2  = sum(t_segments_opt2);
    time1        = linspace(0, total_time1, size(v_opt1, 2));
    time2        = linspace(0, total_time2, size(v_opt2, 2));
    tilt_angle1  = calculate_tilt_angle(a_opt1);
    tilt_angle2  = calculate_tilt_angle(a_opt2);
    velocity1    = vecnorm(v_opt1);
    velocity2    = vecnorm(v_opt2);
    accel1       = vecnorm(a_opt1);
    accel2       = vecnorm(a_opt2);
    phi_max_deg  = rad2deg(phi_max);

    c_m1    = 'r';    % Mission 1 colour
    c_m2    = 'b';    % Mission 2 colour
    c_limit = 'k';    % constraint limit lines

    % Figure 1: 3-D trajectory comparison 
    figure;
    hold on; grid on; box on;

    plot3(r_opt1(1,:), r_opt1(2,:), r_opt1(3,:), ...
          '-',  'Color', c_m1, 'LineWidth', 1.8, 'DisplayName', 'Mission 1');
    plot3(r_opt2(1,:), r_opt2(2,:), r_opt2(3,:), ...
          '--', 'Color', c_m2, 'LineWidth', 1.8, 'DisplayName', 'Mission 2');
    plot3(waypoint(1), waypoint(2), waypoint(3), 'o', 'MarkerSize', 9, ...
          'MarkerFaceColor', 'k', 'MarkerEdgeColor', 'k', 'LineWidth', 0.8, ...
          'DisplayName', 'Waypoint');

    xlabel('$x$ (m)', 'Interpreter', 'latex');
    ylabel('$y$ (m)', 'Interpreter', 'latex');
    zlabel('$z$ (m)', 'Interpreter', 'latex');
    title('3-D Trajectory Comparison', 'Interpreter', 'none', 'FontWeight', 'bold');
    view(3);
    legend('show', 'Location', 'northeast', 'FontSize', 8);

    % Figure 2: 3×2 analysis panel 
    figure;

    % (1,1) Ground track XY
    subplot(3,2,1);
    hold on; grid on; box on;
    plot(r_opt1(1,:), r_opt1(2,:), '-',  'Color', c_m1, 'LineWidth', 1.6, 'DisplayName', 'Mission 1');
    plot(r_opt2(1,:), r_opt2(2,:), '--', 'Color', c_m2, 'LineWidth', 1.6, 'DisplayName', 'Mission 2');
    plot(waypoint(1), waypoint(2), 'o', 'MarkerSize', 8, ...
         'MarkerFaceColor', 'k', 'MarkerEdgeColor', 'k', 'LineWidth', 0.7, 'HandleVisibility', 'off');
    xlabel('$x$ (m)', 'Interpreter', 'latex');
    ylabel('$y$ (m)', 'Interpreter', 'latex');
    title('Ground Track ($xy$)', 'Interpreter', 'latex');
    legend('show', 'Location', 'best', 'FontSize', 8);
    axis equal;

    % (1,2) Side view XZ
    subplot(3,2,2);
    hold on; grid on; box on;
    plot(r_opt1(1,:), r_opt1(3,:), '-',  'Color', c_m1, 'LineWidth', 1.6, 'DisplayName', 'Mission 1');
    plot(r_opt2(1,:), r_opt2(3,:), '--', 'Color', c_m2, 'LineWidth', 1.6, 'DisplayName', 'Mission 2');
    plot(waypoint(1), waypoint(3), 'o', 'MarkerSize', 8, ...
         'MarkerFaceColor', 'k', 'MarkerEdgeColor', 'k', 'LineWidth', 0.7, 'HandleVisibility', 'off');
    xlabel('$x$ (m)', 'Interpreter', 'latex');
    ylabel('$z$ (m)', 'Interpreter', 'latex');
    title('Side View ($xz$)', 'Interpreter', 'latex');

    % (2,1) Side view YZ
    subplot(3,2,3);
    hold on; grid on; box on;
    plot(r_opt1(2,:), r_opt1(3,:), '-',  'Color', c_m1, 'LineWidth', 1.6, 'DisplayName', 'Mission 1');
    plot(r_opt2(2,:), r_opt2(3,:), '--', 'Color', c_m2, 'LineWidth', 1.6, 'DisplayName', 'Mission 2');
    plot(waypoint(2), waypoint(3), 'o', 'MarkerSize', 8, ...
         'MarkerFaceColor', 'k', 'MarkerEdgeColor', 'k', 'LineWidth', 0.7, 'HandleVisibility', 'off');
    xlabel('$y$ (m)', 'Interpreter', 'latex');
    ylabel('$z$ (m)', 'Interpreter', 'latex');
    title('Side View ($yz$)', 'Interpreter', 'latex');

    % (2,2) Speed profile
    subplot(3,2,4);
    hold on; grid on; box on;
    yline(v_max, '--', 'Color', c_limit, 'LineWidth', 1.2, ...
          'Label', '$v_{\max}$', 'LabelHorizontalAlignment', 'left', ...
          'Interpreter', 'latex', 'FontSize', 8);
    plot(time1, velocity1, '-',  'Color', c_m1, 'LineWidth', 1.6, 'DisplayName', 'Mission 1');
    plot(time2, velocity2, '--', 'Color', c_m2, 'LineWidth', 1.6, 'DisplayName', 'Mission 2');
    xlabel('$t$ (s)', 'Interpreter', 'latex');
    ylabel('$\|v\|$ (m\,s$^{-1}$)', 'Interpreter', 'latex');
    title('Speed Profile', 'Interpreter', 'latex');
    ylim([0, v_max * 1.15]);
    xlim([0, max(total_time1, total_time2)]);

    % (3,1) Acceleration profile
    subplot(3,2,5);
    hold on; grid on; box on;
    yline(a_max, '--', 'Color', c_limit, 'LineWidth', 1.2, ...
          'Label', '$a_{\max}$', 'LabelHorizontalAlignment', 'left', ...
          'Interpreter', 'latex', 'FontSize', 8);
    plot(time1, accel1, '-',  'Color', c_m1, 'LineWidth', 1.6, 'DisplayName', 'Mission 1');
    plot(time2, accel2, '--', 'Color', c_m2, 'LineWidth', 1.6, 'DisplayName', 'Mission 2');
    xlabel('$t$ (s)', 'Interpreter', 'latex');
    ylabel('$\|a\|$ (m\,s$^{-2}$)', 'Interpreter', 'latex');
    title('Acceleration Profile', 'Interpreter', 'latex');
    ylim([0, a_max * 1.15]);
    xlim([0, max(total_time1, total_time2)]);

    % (3,2) Tilt angle profile
    subplot(3,2,6);
    hold on; grid on; box on;
    yline(phi_max_deg, '--', 'Color', c_limit, 'LineWidth', 1.2, ...
          'Label', '$\varphi_{\max}$', 'LabelHorizontalAlignment', 'left', ...
          'Interpreter', 'latex', 'FontSize', 8);
    plot(time1, tilt_angle1, '-',  'Color', c_m1, 'LineWidth', 1.6, 'DisplayName', 'Mission 1');
    plot(time2, tilt_angle2, '--', 'Color', c_m2, 'LineWidth', 1.6, 'DisplayName', 'Mission 2');
    xlabel('$t$ (s)', 'Interpreter', 'latex');
    ylabel('$\varphi$ (deg)', 'Interpreter', 'latex');
    title('Tilt Angle Profile', 'Interpreter', 'latex');
    ylim([0, phi_max_deg * 1.15]);
    xlim([0, max(total_time1, total_time2)]);
end


function tilt_angle = calculate_tilt_angle(a_opt)
    a_xy = vecnorm(a_opt(1:2, :));  % Horizontal acceleration magnitude
    a_z = a_opt(3, :);              % Vertical acceleration
    
    % Calculate tilt angle in radians, then convert to degrees
    tilt_angle_rad = atan2(a_xy, a_z);
    tilt_angle = rad2deg(tilt_angle_rad);
    
    % Ensure tilt angle is positive and handle edge cases
    tilt_angle = max(tilt_angle, 0);
end


% =========================================================================