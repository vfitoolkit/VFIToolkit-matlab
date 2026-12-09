function [VKron, Policy]=ValueFnIter_InfHorz_EndogenousVFI_sparse_nod_raw(VKron,N_a,N_z,pi_z,DiscountFactorParamsVec,ReturnMatrix,Howards,MaxHowards,Tolerance,maxiter)
% Endogenous VFI (Bray, 2019): identical iterations to ValueFnIter_InfHorz_sparse_nod_raw, but stops on the span over a of
% V-Vold within each exogenous state (Tolerance applies to that span), and then recovers V in levels.
% Does pretty much exactly the same as ValueFnIter_Case1, only without any decision variable (n_d=0)

pi_z_transpose = transpose(pi_z);

% Precompute variables for Howard improvement step
NaVec = gpuArray.colon(1,N_a)';
NzVec = gpuArray.colon(1,N_z)';
a_ind = repmat(NaVec,N_z,1);
z_ind = repelem(NzVec,N_a,1);
ind   = a_ind+(z_ind-1)*N_a;

%%
tempcounter=1;
currdist=Inf;
while currdist>Tolerance && tempcounter<=maxiter
    VKronold=VKron;

    % Calc the condl expectation term (except beta), which depends on z but not on control variables
    EV=VKronold;
    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=EV*pi_z_transpose; % expectation over zprime as a matrix product
    EV(EVinf*(pi_z_transpose>0)>0)=-Inf; % exact -Inf restoration
    EV=reshape(EV,[size(EVinf,1),1,size(pi_z_transpose,2)]); % sum over z', leaving a singular second dimension

    entireRHS=ReturnMatrix+DiscountFactorParamsVec*EV; %aprime by a by z

    %Calc the max and it's index
    [VKron,Policy]=max(entireRHS,[],1);

    VKron=shiftdim(VKron,1); % a by z

    VKrondist=VKron-VKronold; % a-by-(exogenous states)
    currdist=max(max(VKrondist,[],1)-min(VKrondist,[],1),[],'all'); % endogenous VFI: the span over a, within each exogenous state (max and min omit the NaN from -Inf minus -Inf)
    %disp(currdist)

    % Use Howards Policy Fn Iteration Improvement 
    % (except for first few and last few iterations, as it is not a good idea there)
    if isfinite(currdist) && currdist/Tolerance>10 && tempcounter<MaxHowards

        % Reshape Policy as column vector with size [N_a*N_z,1] 
        Policy_vec=reshape(Policy,[N_a*N_z,1]); 
        % Linear indices of the elements you want in ReturnMatrix
        linIdx = Policy_vec + (a_ind-1)*N_a + (z_ind-1)*N_a*N_a;
        Ftemp = ReturnMatrix(linIdx);
        % Build large sparse matrix
        indp  = Policy_vec+(z_ind-1)*N_a;
        Qmat  = sparse(ind,indp,1,N_a*N_z,N_a*N_z);
        % Howard iterations, with Ftemp and Qmat precomputed
        for Howards_counter=1:Howards
            % The dense expectation has the same -Inf*0=NaN problem as the sparse product below wherever the probability is zero against a
            % -Inf next-period state, so the -Inf entries are zeroed for the matmul and put back where they carry positive probability
            VKronisdead=(VKron==-Inf);
            VKronfinite=VKron;
            VKronfinite(VKronisdead)=0;
            EV_howard = VKronfinite*pi_z_transpose; % (a',z)
            EV_howard(double(VKronisdead)*pi_z_transpose>0)=-Inf;
            EV_howard = reshape(EV_howard,[N_a*N_z,1]);
            % GPU sparse*vector gives NaN when the vector holds -Inf, even where the row has no entry for that column (CPU gives the finite
            % product), so the -Inf entries are zeroed for the product and put back after: a row that puts positive weight on a -Inf entry is
            % -Inf itself. (CoreInfHorzVFIAlgoTests doPart(11); InfHorzGI_InfNaN_proposal.md, class B)
            EV_howardisdead=(EV_howard==-Inf);
            EV_howard(EV_howardisdead)=0;
            VKron = Ftemp+DiscountFactorParamsVec*Qmat*EV_howard;
            VKron(Qmat*double(EV_howardisdead)>0)=-Inf;
            VKron = reshape(VKron,[N_a,N_z]);
        end
    end
    tempcounter=tempcounter+1;
end %end while loop

%% Endogenous VFI: recover V in levels
% Once converged, VKron=T(VKronold) (the Howards step is skipped in the last iteration), and VKron-VKronold is a function of
% the exogenous states only, up to the tolerance. Call that function dexo (the mean over a of the finite entries). Then
% VKronold+c is the fixed point when c=dexo+beta*E[c'] (the expectation of next period exogenous states, given this period's),
% and V=T(VKronold+c)=VKron+beta*E[c'].
VKrondist=VKron-VKronold;
finitedist=isfinite(VKrondist);
VKrondist(~finitedist)=0;
dexo=sum(VKrondist,1)./max(sum(finitedist,1),1); % 1-by-(exogenous states), zero where there is no finite entry
% c solves c=dexo+beta*pi_z*c
cexo=(eye(N_z,'gpuArray')-DiscountFactorParamsVec*pi_z)\dexo'; % z-by-1
VKron=VKron+DiscountFactorParamsVec*(pi_z*cexo)';

Policy=reshape(Policy,[1,N_a,N_z]);

if currdist > Tolerance
    warning(['Value fn iteration has stopped due to reaching the maximum number of iterations ', ...
             '(not due to convergence); can be set by vfoptions.maxiter. ', ...
             'Last currdist = %.16g; tolerance = %.16g.'], ...
             currdist, Tolerance)
end

end
