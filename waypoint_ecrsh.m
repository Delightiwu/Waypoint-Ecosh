function waypoint_mission_single_segment()
    % Run single waypoint mission
    mission_name = 'Waypoint Mission';
    
    r0       = [0; 0; 15];         % Initial position
    waypoint = [15; 15; 15];       % Waypoint position
    rf       = [30; 30; 15];       % Final position
    v0       = [0; 10; 0];         % Initial velocity
    vf       = [10; 0; 0];         % Final velocity
    
    % UAV parameters
    v_max   = 10;
    a_max   = 15;
    phi_max = deg2rad(40);
 
    fprintf('\n=== Running %s ===\n', mission_name);
    
    fprintf('\n--- Solving Full Waypoint Mission (Trapezoidal Collocation) ---\n');
    mission_timer = tic;
    [t_segments_opt, r_opt, v_opt, a_opt, sigma_hist, t_f_hist, t_s_hist] = ...
        uav_waypoint_trajectory_optimization(r0, {waypoint}, rf, v0, vf);
    mission_time = toc(mission_timer);
    
    fprintf('\n=== FINAL RESULTS ===\n');
    fprintf('Total mission time     = %.4f s\n', sum(t_segments_opt));
    fprintf('Computation time       = %.3f s\n', mission_time);
    
    plot_single_mission_results(t_segments_opt, r_opt, v_opt, a_opt, ...
                                r0, waypoint, rf, mission_name, ...
                                v_max, a_max, phi_max);
end
 
% =========================================================================
function [t_segments_opt, r_opt, v_opt, a_opt, sigma_hist, t_f_hist, t_s_hist] = ...
         uav_waypoint_trajectory_optimization(r0, waypoints, rf, v0, vf)
 
    % UAV parameters
    g       = 9.807;
    v_max   = 10;
    a_max   = 15;
    phi_max = deg2rad(40);
    
    N_segments = length(waypoints) + 1;
    all_points = [r0, waypoints{:}, rf];
    segment_weights = ones(1, N_segments);
 
    % Discretisation parameters per segment
    N_per_segment = 81;
    h = 1 / (N_per_segment - 1);   % normalised step size
    
    % Algorithm initialisation
    k          = 1;
    sigma      = zeros(1, N_segments);
    sigma_hist = [];
    t_f_hist   = [];
    t_s_hist   = [];
    max_iter   = 20;
    tol        = 0.001;
    
    % Solver options (ECOS)
    opts = sdpsettings('solver', 'ecos', 'verbose', 1, ...
                       'ecos.maxit',   200, ...
                       'ecos.feastol', 1e-6, ...
                       'ecos.reltol',  1e-5, ...
                       'ecos.abstol',  1e-6);
    
    % ── Supporting-hyperplane iteration ───────────────────────────────────
    while k <= max_iter
        fprintf('Iteration %d: ', k);
        
        [t_segments, t_s_segments, r, v_bar, a_bar] = ...
            solve_multi_segment_problem(sigma, all_points, segment_weights, v0, vf, ...
                                        g, v_max, a_max, phi_max, ...
                                        N_per_segment, h, opts);
        
        if isempty(t_segments)
            error('Solver failed in iteration %d', k);
        end
        
        total_time = sum(t_segments);
        sigma_hist = [sigma_hist; sigma];
        t_f_hist   = [t_f_hist;  total_time];
        t_s_hist(k,:) = t_s_segments;
        
        % Check convergence and update sigma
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
        solve_multi_segment_problem(sigma, all_points, segment_weights, v0, vf, ...
                                    g, v_max, a_max, phi_max, ...
                                    N_per_segment, h, opts);
    
    % Scale back to physical variables.
    % Each point is divided by the t_f of whichever segment owns it,
    % using the same get_segment_index logic as the path constraints --
    % this guarantees the recovered v_opt/a_opt respect the same
    % segment assignment and never produce spurious constraint violations.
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
 
% =========================================================================
function [t_segments, t_s_segments, r_val, v_bar_val, a_bar_val] = ...
         solve_multi_segment_problem(sigma, all_points, segment_weights, v0, vf, ...
                                     g, v_max, a_max, phi_max, ...
                                     N_per_segment, h, opts)
 
    N_segments   = length(all_points) - 1;
    total_points = N_segments * (N_per_segment - 1) + 1;
    
    % Decision variables
    t_segments   = sdpvar(1, N_segments);
    t_s_segments = sdpvar(1, N_segments);
    r     = sdpvar(3, total_points);
    v_bar = sdpvar(3, total_points);
    a_bar = sdpvar(3, total_points);
    
    constraints = [];
    
    % ── DYNAMICS — Trapezoidal collocation ────────────────────────────────
    %
    %   Euler (forward):
    %     r_{i+1}     = r_i     + h * v_bar_i
    %     v_bar_{i+1} = v_bar_i + h * (a_bar_i + t_s * g_vec)
    %
    %   Trapezoidal (Hermite-Simpson, 2nd-order accurate):
    %     r_{i+1}     = r_i     + h/2 * (v_bar_i     + v_bar_{i+1})
    %     v_bar_{i+1} = v_bar_i + h/2 * [(a_bar_i   + t_s * g_vec)
    %                                   + (a_bar_{i+1} + t_s * g_vec)]
    %
    %   Both v_bar and a_bar at i+1 appear on the RHS, so the trapezoidal
    %   rule yields an implicit update — YALMIP handles this natively as a
    %   set of linear equality constraints over all decision variables.
    % ─────────────────────────────────────────────────────────────────────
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
 
        % Trapezoidal integration within segment
        for i = segment_start : min(segment_end-1, total_points-1)
            % Position update  (trapezoidal)
            constraints = [constraints, ...
                r(:,i+1) == r(:,i) + (h/2) * (v_bar(:,i) + v_bar(:,i+1))];
 
            % Velocity update  (trapezoidal; gravity term is constant over
            %                   the interval so it simplifies to h * t_s * g_vec)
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
 
    % ── PATH CONSTRAINTS ─────────────────────────────────────────────────
    for i = 1:total_points
        seg_index = get_segment_index(i, N_per_segment, N_segments);
        t_f_seg   = t_segments(seg_index);
        t_s_seg   = t_s_segments(seg_index);
 
        % Speed constraint  ||v_bar|| <= v_max * t_f
        constraints = [constraints, norm(v_bar(:,i)) <= v_max * t_f_seg];
 
        % Acceleration constraint  ||a_bar|| <= a_max * t_s
        constraints = [constraints, norm(a_bar(:,i)) <= a_max * t_s_seg];
 
        % Thrust direction (tilt angle) constraint
        constraints = [constraints, norm(a_bar(1:2,i)) <= tan(phi_max) * a_bar(3,i)];
 
        % Positive vertical thrust (physical feasibility)
        constraints = [constraints, a_bar(3,i) >= 0.01 * t_s_seg];
    end
 
    % ── EXACT CONVEX RELAXATION (supporting-hyperplane linearisation) ─────
    %   Relax  t_s >= t_f^2  (SOC inequality).
    %   The supporting hyperplane modifies the objective so the relaxation
    %   is tight at the optimum (lossless).
    for seg = 1:N_segments
        constraints = [constraints, t_s_segments(seg) >= t_segments(seg)^2];
    end
 
    % ── NON-NEGATIVITY ────────────────────────────────────────────────────
    for seg = 1:N_segments
        constraints = [constraints, t_segments(seg)   >= 0.1];
        constraints = [constraints, t_s_segments(seg) >= 0.1];
    end
 
    % ── OBJECTIVE — linearised supporting-hyperplane form ─────────────────
    %   min  sum_i [ t_s_i  -  sigma_i * t_f_i ]
    objective = 0;
    for seg = 1:N_segments
        objective = objective + (t_s_segments(seg) - sigma(seg) * t_segments(seg));
    end
 
    % ── SOLVE ─────────────────────────────────────────────────────────────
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
 
% =========================================================================
%  INDEX HELPERS
% =========================================================================
function indices = get_segment_indices(seg, N_per_segment, total_points, N_segments)
    seg_start = (seg-1)*(N_per_segment-1) + 1;
    if seg > 1
        seg_start = seg_start + 1;
    end
    seg_end = seg_start + N_per_segment - 1;
    if seg_end > total_points
        seg_end = total_points;
    end
    indices = seg_start:seg_end;
end
 
function seg_index = get_segment_index(i, N_per_segment, N_segments)
    seg_index = min(ceil((i-1) / (N_per_segment-1)) + 1, N_segments);
end
 
function plot_single_mission_results(t_segments_opt, r_opt, v_opt, a_opt, ...
                                     r0, waypoint, rf, ~, ...
                                     v_max, a_max, phi_max)
% PLOT_SINGLE_MISSION_RESULTS  Publication-quality plots for thesis.
%
%   Produces two figures:
%     Figure 1 — 3-D trajectory (standalone, full-page width)
%     Figure 2 — 2x3 analysis panel (ground track, side views,
%                velocity, acceleration, tilt angle)
 
    % Global style

    total_time      = sum(t_segments_opt);
    N               = size(v_opt, 2);
    time            = linspace(0, total_time, N);
    tilt_angle      = calculate_tilt_angle(a_opt);   % degrees
    velocity_mag    = vecnorm(v_opt);
    accel_mag       = vecnorm(a_opt);
 
    % Colour palette (accessible, printer-friendly)
    c_traj   = 'b';  %trajectory
    c_wp     = 'k';  % waypoint marker
    c_limit  = 'k';  %limit lines
 
    % ─────────────────────────────────────────────────────────────────────
    %  FIGURE 1 — 3-D Trajectory
    % ─────────────────────────────────────────────────────────────────────
    fig1 = figure;
 
    ax3d = axes(fig1);
    hold(ax3d, 'on');  grid(ax3d, 'on');  box(ax3d, 'on');
 
    % Trajectory line
    plot3(ax3d, r_opt(1,:), r_opt(2,:), r_opt(3,:), ...
          'Color', c_traj, 'LineWidth', 1.8, 'DisplayName', 'Trajectory');
 
    % Waypoint marker
    plot3(ax3d, waypoint(1), waypoint(2), waypoint(3), ...
          'o', 'MarkerSize', 9, 'MarkerFaceColor', c_wp, ...
          'MarkerEdgeColor', 'k', 'LineWidth', 0.8, 'DisplayName', 'Waypoint');
 
    % Axes
    xlabel(ax3d, '$x$ (m)', 'Interpreter', 'latex');
    ylabel(ax3d, '$y$ (m)', 'Interpreter', 'latex');
    zlabel(ax3d, '$z$ (m)', 'Interpreter', 'latex');
    title(ax3d,'3-D Optimal Trajectory', ...
          'Interpreter', 'none', 'FontWeight', 'bold');
 
    view(3);
    legend(ax3d, 'show', 'Location', 'northeast', 'FontSize', 8);
 
    % ─────────────────────────────────────────────────────────────────────
    %  FIGURE 2 — Analysis Panel (2 × 3)
    % ─────────────────────────────────────────────────────────────────────
    fig2 = figure;
 
    % ── (1,1) Ground track XY ────────────────────────────────────────────
    ax(1) = subplot(3,2,1);
    hold(ax(1),'on'); grid(ax(1),'on'); box(ax(1),'on');
 
    plot(ax(1), r_opt(1,:), r_opt(2,:), 'Color', c_traj, 'LineWidth', 1.6);
    plot(ax(1), waypoint(1), waypoint(2), 'o', 'MarkerSize',8, ...
         'MarkerFaceColor', c_wp,  'MarkerEdgeColor','k','LineWidth',0.7, ...
         'HandleVisibility','off');
 
    xlabel(ax(1), '$x$ (m)', 'Interpreter','latex');
    ylabel(ax(1), '$y$ (m)', 'Interpreter','latex');
    title(ax(1),  'Ground Track ($xy$)', 'Interpreter','latex');
    axis(ax(1), 'equal');
 
    % ── (1,2) Side view XZ ───────────────────────────────────────────────
    ax(2) = subplot(3,2,2);
    hold(ax(2),'on'); grid(ax(2),'on'); box(ax(2),'on');
 
    plot(ax(2), r_opt(1,:), r_opt(3,:), 'Color', c_traj, 'LineWidth', 1.6);
    plot(ax(2), waypoint(1), waypoint(3), 'o','MarkerSize',8, ...
         'MarkerFaceColor',c_wp,'MarkerEdgeColor','k','LineWidth',0.7, ...
         'HandleVisibility','off');
 
    xlabel(ax(2), '$x$ (m)', 'Interpreter','latex');
    ylabel(ax(2), '$z$ (m)', 'Interpreter','latex');
    title(ax(2),  'Side View ($xz$)', 'Interpreter','latex');
 
    % ── (1,3) Side view YZ ───────────────────────────────────────────────
    ax(3) = subplot(3,2,3);
    hold(ax(3),'on'); grid(ax(3),'on'); box(ax(3),'on');
 
    plot(ax(3), r_opt(2,:), r_opt(3,:), 'Color', c_traj, 'LineWidth', 1.6);
    plot(ax(3), waypoint(2), waypoint(3), 'o','MarkerSize',8, ...
         'MarkerFaceColor',c_wp,'MarkerEdgeColor','k','LineWidth',0.7, ...
         'HandleVisibility','off');
 
    xlabel(ax(3), '$y$ (m)', 'Interpreter','latex');
    ylabel(ax(3), '$z$ (m)', 'Interpreter','latex');
    title(ax(3),  'Side View ($yz$)', 'Interpreter','latex');
 
    % ── (2,1) Velocity profile ────────────────────────────────────────────
    ax(4) = subplot(3,2,4);
    hold(ax(4),'on'); grid(ax(4),'on'); box(ax(4),'on');
 
    % Constraint limit
    yline(ax(4), v_max, '--', 'Color', c_limit, 'LineWidth', 1.2, ...
          'Label', '$v_{\max}$', 'LabelHorizontalAlignment','left', ...
          'Interpreter','latex', 'FontSize', 8);
 
    plot(ax(4), time, velocity_mag, 'Color', c_traj, 'LineWidth', 1.6);
 
    xlabel(ax(4), '$t$ (s)',     'Interpreter','latex');
    ylabel(ax(4), '$\|v\|$ (m\,s$^{-1}$)', 'Interpreter','latex');
    title(ax(4),  'Speed Profile', 'Interpreter','latex');
    ylim(ax(4),   [0, v_max * 1.15]);
    xlim(ax(4),   [0, total_time]);
 
    % ── (2,2) Acceleration profile ────────────────────────────────────────
    ax(5) = subplot(3,2,5);
    hold(ax(5),'on'); grid(ax(5),'on'); box(ax(5),'on');
 
    yline(ax(5), a_max, '--', 'Color', c_limit, 'LineWidth', 1.2, ...
          'Label', '$a_{\max}$', 'LabelHorizontalAlignment','left', ...
          'Interpreter','latex', 'FontSize', 8);
 
    plot(ax(5), time, accel_mag, 'Color', c_traj, 'LineWidth', 1.6);
 
    xlabel(ax(5), '$t$ (s)',      'Interpreter','latex');
    ylabel(ax(5), '$\|a\|$ (m\,s$^{-2}$)', 'Interpreter','latex');
    title(ax(5),  'Acceleration Profile', 'Interpreter','latex');
    ylim(ax(5),   [0, a_max * 1.15]);
    xlim(ax(5),   [0, total_time]);
 
    % ── (2,3) Tilt angle profile ──────────────────────────────────────────
    ax(6) = subplot(3,2,6);
    hold(ax(6),'on'); grid(ax(6),'on'); box(ax(6),'on');
 
    phi_max_deg = rad2deg(phi_max);
    yline(ax(6), phi_max_deg, '--', 'Color', c_limit, 'LineWidth', 1.2, ...
          'Label', '$\varphi_{\max}$', 'LabelHorizontalAlignment','left', ...
          'Interpreter','latex', 'FontSize', 8);
 
    plot(ax(6), time, tilt_angle, 'Color', c_traj, 'LineWidth', 1.6);
 
    xlabel(ax(6), '$t$ (s)',          'Interpreter','latex');
    ylabel(ax(6), '$\varphi$ (deg)', 'Interpreter','latex');
    title(ax(6),  'Tilt Angle Profile', 'Interpreter','latex');
    ylim(ax(6),   [0, phi_max_deg * 1.15]);
    xlim(ax(6),   [0, total_time]);
end
 
 
% =========================================================================
function tilt_angle = calculate_tilt_angle(a_opt)
% CALCULATE_TILT_ANGLE  Returns tilt angle in degrees from acceleration.
    a_xy            = vecnorm(a_opt(1:2, :));
    a_z             = a_opt(3, :);
    tilt_angle_rad  = atan2(a_xy, a_z);
    tilt_angle      = max(rad2deg(tilt_angle_rad), 0);
end

% Run the single mission
waypoint_mission_single_segment();