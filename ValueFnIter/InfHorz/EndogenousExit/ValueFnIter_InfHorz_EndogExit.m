function [V, Policy, ExitPolicy]=ValueFnIter_InfHorz_EndogExit(V0, n_d,n_a,n_z,d_grid,a_grid,z_gridvals, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% Solves infinite-horizon 'Case 1' value function problems with Endogenous Exit

% It is only intended that this is called indirectly by ValueFnIter_Case1()

if ~isfield(vfoptions,'endogenousexit')
    vfoptions.endogenousexit=0;
end
if ~isfield(vfoptions,'endofperiodexit')
    vfoptions.endofperiodexit=0; % This has not yet been implemented as an option that can be activated.
end
if ~isfield(vfoptions,'keeppolicyonexit')
    vfoptions.keeppolicyonexit=0;
end

V=nan; % Matlab was complaining that V was not assigned

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
d_gridvals=CreateGridvals(n_d,d_grid,1);

l_a=length(n_a);
l_z=length(n_z);

% Make sure that the inputs specifically required for endogenous exit have been included.
if ~isfield(vfoptions,'ReturnToExitFn')
    error('vfoptions.endogenousexit=1 requires that you specify vfoptions.ReturnToExitFn');
end
if isfield(vfoptions,'SemiEndogShock') && n_d(1)~=0
    % Only the nod raws take a semi-endogenous shock; the dispatch below reads
    % vfoptions.SemiEndogShock inside the n_d(1)==0 branch only. Without this it was silently
    % ignored and the plain (non-semi-endogenous) model was solved instead, with no warning.
    error('vfoptions.SemiEndogShock with endogenousexit=1 is only implemented without d (n_d=0)');
end

%%
DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames);
% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames);
% The 'return to exit function' parameters (in order)
temp=getAnonymousFnInputNames(vfoptions.ReturnToExitFn);
if length(temp)>(l_a+l_z)
    ReturnToExitFnParamNames={temp{l_a+l_z+1:end}}; % the first inputs will always be (a,z)
else
    ReturnToExitFnParamNames={};
end
ReturnToExitFnParamsVec=CreateVectorFromParams(Parameters, ReturnToExitFnParamNames);

%%
if vfoptions.lowmemory==0

    %% CreateReturnFnMatrix_Disc_CPU creates a matrix of dimension (d and aprime)-by-a-by-z.
    % Since the return function is independent of time creating it once and
    % then using it every iteration is good for speed, but it does use a
    % lot of memory.

    if vfoptions.parallel==2
        ReturnMatrix=CreateReturnFnMatrix_Disc(ReturnFn, n_d, n_a, n_z, d_gridvals, a_grid, z_gridvals, ReturnFnParamsCell,0);
        ReturnToExitMatrix=CreateReturnToExitFnMatrix_Case1_Disc_Par2(vfoptions.ReturnToExitFn, n_a, n_z, a_grid, z_gridvals, ReturnToExitFnParamsVec);
    else % CPU
        ReturnMatrix=CreateReturnFnMatrix_Disc_CPU(ReturnFn, n_d, n_a, n_z, d_grid, a_grid, z_gridvals, ReturnFnParamsCell,0);
        ReturnToExitMatrix=CreateReturnToExitFnMatrix_Case1_Disc(vfoptions.ReturnToExitFn, n_a, n_z, a_grid, z_gridvals, ReturnToExitFnParamsVec);
    end

    %%
    V0Kron=reshape(V0,[N_a,N_z]);

    if n_d(1)==0
        if isfield(vfoptions,'SemiEndogShock')
            pi_z_semiendog=vfoptions.SemiEndogShock;
            if vfoptions.parallel==0     % On CPU
                [VKron,Policy,ExitPolicy]=ValueFnIter_InfHorz_EndogExit_SemiEndog_nod_raw(V0Kron, N_a, N_z, pi_z_semiendog, DiscountFactorParamsVec, ReturnMatrix, ReturnToExitMatrix, vfoptions.howards, vfoptions.maxhowards, vfoptions.tolerance, vfoptions.keeppolicyonexit);
            elseif vfoptions.parallel==1 % On Parallel CPU
                [VKron,Policy,ExitPolicy]=ValueFnIter_InfHorz_EndogExit_SemiEndog_nod_Par1_raw(V0Kron, N_a, N_z, pi_z_semiendog, DiscountFactorParamsVec, ReturnMatrix, ReturnToExitMatrix, vfoptions.howards, vfoptions.maxhowards, vfoptions.tolerance, vfoptions.keeppolicyonexit);
            elseif vfoptions.parallel==2 % On GPU
                pi_z_semiendog=gpuArray(pi_z_semiendog);
                [VKron,Policy,ExitPolicy]=ValueFnIter_InfHorz_EndogExit_SemiEndog_nod_Par2_raw(V0Kron, n_a, n_z, pi_z_semiendog, DiscountFactorParamsVec, ReturnMatrix, ReturnToExitMatrix, vfoptions.howards, vfoptions.maxhowards, vfoptions.tolerance, vfoptions.keeppolicyonexit); %  a_grid, z_grid,
            end
        else
            if vfoptions.parallel==0     % On CPU
                [VKron,Policy,ExitPolicy]=ValueFnIter_InfHorz_EndogExit_nod_raw(V0Kron, N_a, N_z, pi_z, DiscountFactorParamsVec, ReturnMatrix, ReturnToExitMatrix, vfoptions.howards, vfoptions.maxhowards, vfoptions.tolerance, vfoptions.keeppolicyonexit);
            elseif vfoptions.parallel==1 % On Parallel CPU
                [VKron,Policy,ExitPolicy]=ValueFnIter_InfHorz_EndogExit_nod_Par1_raw(V0Kron, N_a, N_z, pi_z, DiscountFactorParamsVec, ReturnMatrix, ReturnToExitMatrix, vfoptions.howards, vfoptions.maxhowards, vfoptions.tolerance, vfoptions.keeppolicyonexit);
            elseif vfoptions.parallel==2 % On GPU
                [VKron,Policy,ExitPolicy]=ValueFnIter_InfHorz_EndogExit_nod_Par2_raw(V0Kron, n_a, n_z, pi_z, DiscountFactorParamsVec, ReturnMatrix, ReturnToExitMatrix, vfoptions.howards, vfoptions.maxhowards, vfoptions.tolerance, vfoptions.keeppolicyonexit); %  a_grid, z_grid,
            end
        end

        Policy=shiftdim(Policy,-1);
    else
        if vfoptions.parallel==0 % On CPU
            [VKron, Policy,ExitPolicy]=ValueFnIter_InfHorz_EndogExit_raw(V0Kron, N_d,N_a,N_z, pi_z, DiscountFactorParamsVec, ReturnMatrix, ReturnToExitMatrix, vfoptions.howards, vfoptions.maxhowards,vfoptions.tolerance, vfoptions.keeppolicyonexit);
        elseif vfoptions.parallel==1 % On Parallel CPU
            [VKron, Policy,ExitPolicy]=ValueFnIter_InfHorz_EndogExit_Par1_raw(V0Kron, N_d,N_a,N_z, pi_z, DiscountFactorParamsVec, ReturnMatrix, ReturnToExitMatrix, vfoptions.howards, vfoptions.maxhowards,vfoptions.tolerance, vfoptions.keeppolicyonexit);
        elseif vfoptions.parallel==2 % On GPU
            [VKron, Policy,ExitPolicy]=ValueFnIter_InfHorz_EndogExit_Par2_raw(V0Kron, n_d,n_a,n_z, pi_z, DiscountFactorParamsVec, ReturnMatrix, ReturnToExitMatrix, vfoptions.howards, vfoptions.maxhowards,vfoptions.tolerance, vfoptions.keeppolicyonexit);
        end
    end

elseif vfoptions.lowmemory==1
    error('vfoptions.endogenousexit does not allow vfoptions.lowmemory=1');
end



%% Cleaning up the output
V=reshape(VKron,[n_a,n_z]);
ExitPolicy=reshape(ExitPolicy,[n_a,n_z]);
if N_d==0
    Policy=UnKronPolicyIndexes1_z(Policy, n_a, n_a, n_z, vfoptions);
else
    Policy=UnKronPolicyIndexes2_z(Policy, n_d, n_a, n_a, n_z, vfoptions);
end
if vfoptions.keeppolicyonexit==0
    % Restore the zeros that mark 'this firm exits'. The raws put them in, but the UnKron family
    % unpacks with mod(), and mod(-1,n)+1 is n, so a zero comes back out as the largest index.
    % (The retired UnKronPolicyIndexes_Case1 used rem(), which returns 0 there, so this survived
    % until the UnKron migration.) It matters because EvalFnOnAgentDist_*_Mass adds one to the
    % policy at the exiting states, counting on the zero, and n+1 is off the end of the grid.
    Policy=Policy.*shiftdim(1-ExitPolicy,-1);
end

end