function [VKron, Policy]=ValueFnIter_InfHorz_EndogenousVFI_SemiExo_postGI_HowardGreedy_nod1_e_raw(VKron, n_d2, n_a, n_semiz, n_z, n_e, d2_gridvals, a_grid, bothz_gridvals, e_gridvals, pi_z, pi_semiz, pi_e, DiscountFactorParamsVec, ReturnMatrix, ReturnFn, ReturnFnParamsCell, vfoptions)
% Endogenous VFI (Bray, 2019): identical iterations to ValueFnIter_InfHorz_SemiExo_postGI_HowardGreedy_nod1_e_raw, but every loop stops on the
% span over (a,semiz) of V-Vold within each (z,e) (tolerances apply to that span), and V is recovered in levels after
% each fine-grid loop.
% Greedy Howards (a.k.a. Policy Function Iteration): Howards is done by solving the linear system for V given the
% policy, using the sparse transition matrix from each state to next period's states, with probabilities
% pi_semiz(semiz,semizprime,d2) at the optimal d2 times the z and e probabilities (and on the fine stage the two aprime
% grid points with the interpolation weights).
% postGI (grid interpolation layer), with semi-exogenous state semiz, markov z and iid e. The only decision variable is d2,
% which determines the transition probabilities of semiz: pi_semiz(semiz,semizprime,d2).
% VKron is a-by-(semiz,z)-by-e, ReturnMatrix is the coarse (d2,aprime)-by-a-by-(semiz,z)-by-e [semiz varies first, then z, then e]
% pi_e is a column vector of probabilities
% Policy is returned as [d2; aprime lower grid index; L2 index; L2flag]
%
% First solve on the coarse grid (as ValueFnIter_InfHorz_SemiExo_nod1_e_raw) until near convergence. Then, around the
% coarse optimal aprime of each state, consider +-vfoptions.maxaprimediff coarse points with vfoptions.ngridinterp
% points between each, and solve choosing (d2,aprime) jointly on these fine points: d2 cannot be refined out, as it
% determines EV through pi_semiz, so EV(aprime,semiz,z,d2) is interpolated for every d2. EV does not depend on e (it
% is iid), so it is the same for every e, but the window (around the coarse optimum) differs by e.

N_d2=prod(n_d2);
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_e=prod(n_e);
N_bothz=N_semiz*N_z;
n_bothz=[n_semiz,n_z];

ReturnMatrix=reshape(ReturnMatrix,[N_d2,N_a,N_a,N_semiz,N_z,N_e]);

pi_e_alt=shiftdim(pi_e,-3); % 1-by-1-by-1-by-eprime
pi_semiz_alt=permute(pi_semiz,[4,2,1,5,3]); % 1-by-semizprime-by-semiz-by-1-by-d2

% For Howards we need
addindexforstate=gpuArray(N_d2*N_a*(0:1:N_a*N_bothz*N_e-1)'); % index for (a,semiz,z,e), for indexing ReturnMatrix at (d2,aprime)
semizind=gpuArray(repmat(repelem((1:1:N_semiz)',N_a,1),N_z*N_e,1)); % semiz of each state (a,semiz,z,e)
zind=gpuArray(repmat(repelem((1:1:N_z)',N_a*N_semiz,1),N_e,1)); % z of each state (a,semiz,z,e)
EVcolindex=N_a*gpuArray(0:1:N_semiz-1)+N_a*N_semiz*(zind-1); % [N_a*N_bothz*N_e,N_semiz], index for (semizprime,z) in EVz (which is aprime-by-semizprime-by-z)
Pindex=semizind+N_semiz*gpuArray(0:1:N_semiz-1); % [N_a*N_bothz*N_e,N_semiz], index for (semiz,semizprime) in pi_semiz
spI=gpuArray.speye(N_a*N_bothz*N_e);
stateind=gpuArray((1:1:N_a*N_bothz*N_e)'); % rows of the Howards matrix
greedycolindex=gpuArray(reshape(N_a*(0:1:N_semiz-1)'+N_a*N_semiz*(0:1:N_z-1)+N_a*N_semiz*N_z*shiftdim(0:1:N_e-1,-1),[1,N_semiz*N_z*N_e])); % (semizprime,zprime,eprime), semizprime fastest
greedyprobe=repelem(reshape(pi_e,[1,N_e]),1,N_semiz*N_z); % [1,N_semiz*N_z*N_e], pi_e(eprime) for each column of greedycolindex

%% First, just consider a_grid for next period
tempcounter=1;
currdist=Inf;
while currdist>(vfoptions.multigridswitch*vfoptions.tolerance) && tempcounter<=vfoptions.maxiter
    VKronold=VKron;

    % Calc the condl expectation term (except beta), which depends on (semiz,z) and d2
    % First the expectation over eprime, which is iid
    EVe=reshape(VKronold,[N_a,N_semiz,N_z,N_e]).*pi_e_alt;
    EVe(isnan(EVe))=0; % multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the probabilities)
    EVe=sum(EVe,4); % sum over eprime, aprime-by-semizprime-by-zprime
    % Then the expectation over zprime
    EVz=EVe;
    EVinf=(EVz==-Inf);
    EVz(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EVz=reshape(EVz,[],size(pi_z',1))*pi_z'; % expectation over zprime as a matrix product, leading dims folded
    EVz(reshape(EVinf,[],size(pi_z',1))*(pi_z'>0)>0)=-Inf; % exact -Inf restoration
    EVz=reshape(EVz,[size(EVinf,1),size(EVinf,2),1,size(pi_z',2)]); % sum over zprime, aprime-by-semizprime-by-1-by-z
    % Then the expectation over semizprime, conditional on semiz and d2
    EV=reshape(EVz,[N_a,N_semiz,1,N_z]).*pi_semiz_alt;
    EV(isnan(EV))=0; % multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
    EV=sum(EV,2); % sum over semizprime, aprime-by-1-by-semiz-by-z-by-d2
    EV=permute(EV,[5,1,2,3,4]); % d2-by-aprime-by-1-by-semiz-by-z

    entireRHS=ReturnMatrix+DiscountFactorParamsVec*EV; % d2 by aprime by a by semiz by z by e (EV autoexpands over a and e)

    % Calc the max and it's index
    [VKron,Policy]=max(reshape(entireRHS,[N_d2*N_a,N_a*N_bothz*N_e]),[],1);
    VKron=reshape(VKron,[N_a,N_bothz,N_e]);

    VKrondist=reshape(VKron,[N_a*N_semiz,numel(VKron)/(N_a*N_semiz)])-reshape(VKronold,[N_a*N_semiz,numel(VKronold)/(N_a*N_semiz)]); % (a,semiz)-by-(exogenous states)
    currdist=max(max(VKrondist,[],1)-min(VKrondist,[],1),[],'all'); % endogenous VFI: the span over (a,semiz), within each exogenous state (semiz transitions depend on d, so semiz is endogenous here) (max and min omit the NaN from -Inf minus -Inf)

    % Use Howards Policy Fn Iteration Improvement (except for first few and last few iterations, as it is not a good idea there)
    if isfinite(currdist) && currdist/vfoptions.tolerance>10 && tempcounter<vfoptions.maxhowards
        Policy=Policy(:); % (d2,aprime) index for each state (a,semiz,z,e)
        Ftemp=ReturnMatrix(Policy+addindexforstate); % keep return function of optimal policy for using in Howards
        Policy_d2=rem(Policy-1,N_d2)+1;
        Policy_aprime=ceil(Policy/N_d2);
        EVindex=Policy_aprime+EVcolindex; % [N_a*N_bothz*N_e,N_semiz], index for (aprime,semizprime,z) in EVz
        Pdz=pi_semiz(Pindex+N_semiz*N_semiz*(Policy_d2-1)); % [N_a*N_bothz*N_e,N_semiz], pi_semiz(semiz,semizprime,d2) at the optimal d2

        T_E=sparse(repmat(stateind,1,N_semiz*N_z*N_e),Policy_aprime+greedycolindex,repmat(Pdz,1,N_z*N_e).*repmat(repelem(pi_z(zind,:),1,N_semiz),1,N_e).*greedyprobe,N_a*N_bothz*N_e,N_a*N_bothz*N_e); % row (a,semiz,...) to column (aprime,semizprime,...)
        % Greedy Howards with -Inf in V: a direct solve is global, so one -Inf in Ftemp gives NaN everywhere, and a finite Ftemp at a
        % state whose policy puts positive weight on a dead state gives a finite V where the truth is -Inf. So solve on the live states
        % only: a state is dead if V is -Inf there or if its policy puts positive weight on a dead state (the closure under T_E);
        % (I-beta*T_E) is block triangular in live-then-dead order, so the live block solves exactly on its own and V is -Inf on the
        % dead set. (CoreInfHorzVFIAlgoTests doPart(11); InfHorzGI_InfNaN_proposal.md, section 8)
        dead=(VKron(:)==-Inf);
        if any(dead)
            newdead=dead;
            while any(newdead)
                newdead=(T_E*double(dead)>0) & ~dead;
                dead=dead | newdead;
            end
            live=~dead;
            N_live=gather(sum(live));
            livemap=cumsum(live);
            [T_Erow,T_Ecol,T_Eval]=find(T_E);
            keep=live(T_Erow) & live(T_Ecol); % a live row has no positive weight on a dead column, so this is just the live rows
            T_E=sparse(livemap(T_Erow(keep)),livemap(T_Ecol(keep)),T_Eval(keep),N_live,N_live);
            VKrontemp=-Inf(numel(Ftemp),1,'gpuArray');
            VKrontemp(live)=(gpuArray.speye(N_live)-DiscountFactorParamsVec*T_E)\Ftemp(live);
            VKron=reshape(VKrontemp,size(VKron));
        else
            VKron=reshape((spI-DiscountFactorParamsVec*T_E)\Ftemp,size(VKron));
        end
    end

    tempcounter=tempcounter+1;

end
Policy_aprime=reshape(ceil(Policy/N_d2),[1,N_a,N_bothz,N_e]); % coarse optimal aprime (at the optimal d2)

%% Now that we have solved on the rough grid, we resolve on the fine grid
% Consider +-vfoptions.maxaprimediff coarse points around the coarse optimal aprime, and interpolate between them
n_aprimediff=1+2*vfoptions.maxaprimediff;
N_aprimediff=prod(n_aprimediff);
aprimeshifter=min(max(Policy_aprime,1+vfoptions.maxaprimediff),N_a-vfoptions.maxaprimediff);
aprimeindex=(-vfoptions.maxaprimediff:1:vfoptions.maxaprimediff)' +aprimeshifter; % size n_aprimediff-by-n_a-by-n_bothz-by-n_e
aprime_grid=a_grid(aprimeindex);
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n_aprime=n_aprimediff+(n_aprimediff-1)*vfoptions.ngridinterp;
N_aprime=prod(n_aprime);
aprime_grid=interp1((1:1:N_aprimediff)',aprime_grid,linspace(1,N_aprimediff,N_aprimediff+(N_aprimediff-1)*vfoptions.ngridinterp)');
% Note: aprime_grid is N_aprime-by-N_a-by-N_bothz-by-N_e

ReturnMatrixfine=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d2, n_bothz, n_e, d2_gridvals, aprime_grid, a_grid, bothz_gridvals, e_gridvals, ReturnFnParamsCell,1); % d2-by-aprime(fine)-by-a-by-(semiz,z)-by-e

EVinterpindex1=(1:1:N_aprimediff)';
EVinterpindex2=linspace(1,N_aprimediff,N_aprimediff+(N_aprimediff-1)*vfoptions.ngridinterp)';

% Index for EV(aprime,(semiz,z),d2) at the window points of each state (a,semiz,z,e), for every d2
aprimeindexbothzd2=aprimeindex+N_a*shiftdim(gpuArray(0:1:N_bothz-1),-1)+N_a*N_bothz*shiftdim(gpuArray(0:1:N_d2-1),-3); % [N_aprimediff,N_a,N_bothz,N_e,N_d2]

% For Howards we need
addindexforstatefine=gpuArray(N_d2*N_aprime*(0:1:N_a*N_bothz*N_e-1)'); % index for (a,semiz,z,e), for indexing ReturnMatrixfine at (d2,aprime)

%% Now switch to considering the fine/interpolated aprime_grid
tempcounter=1; % reset the counter
currdist=1; % force going into the next while loop at least one iteration
while currdist>vfoptions.tolerance && tempcounter<=vfoptions.maxiter
    VKronold=VKron;

    % Calc the condl expectation term (except beta), which depends on (semiz,z) and d2
    EVe=reshape(VKronold,[N_a,N_semiz,N_z,N_e]).*pi_e_alt;
    EVe(isnan(EVe))=0;
    EVe=sum(EVe,4); % sum over eprime
    EVz=EVe;
    EVinf=(EVz==-Inf);
    EVz(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EVz=reshape(EVz,[],size(pi_z',1))*pi_z'; % expectation over zprime as a matrix product, leading dims folded
    EVz(reshape(EVinf,[],size(pi_z',1))*(pi_z'>0)>0)=-Inf; % exact -Inf restoration
    EVz=reshape(EVz,[size(EVinf,1),size(EVinf,2),1,size(pi_z',2)]); % sum over zprime, aprime-by-semizprime-by-1-by-z
    EV=reshape(EVz,[N_a,N_semiz,1,N_z]).*pi_semiz_alt;
    EV(isnan(EV))=0;
    EV=reshape(sum(EV,2),[N_a,N_bothz,N_d2]); % sum over semizprime, aprime-by-(semiz,z)-by-d2
    EV=EV(aprimeindexbothzd2); % [N_aprimediff,N_a,N_bothz,N_e,N_d2]
    % Interpolate EV over aprime_grid
    EVinterp=interp1(EVinterpindex1,EV,EVinterpindex2); % [N_aprime,N_a,N_bothz,N_e,N_d2]
    EVinterp=permute(EVinterp,[5,1,2,3,4]); % d2-by-aprime(fine)-by-a-by-(semiz,z)-by-e

    entireRHS=ReturnMatrixfine+DiscountFactorParamsVec*EVinterp; % d2 by aprime(fine) by a by (semiz,z) by e

    % Calc the max and it's index
    [VKron,Policy]=max(reshape(entireRHS,[N_d2*N_aprime,N_a*N_bothz*N_e]),[],1);
    VKron=reshape(VKron,[N_a,N_bothz,N_e]);

    VKrondist=reshape(VKron,[N_a*N_semiz,numel(VKron)/(N_a*N_semiz)])-reshape(VKronold,[N_a*N_semiz,numel(VKronold)/(N_a*N_semiz)]); % (a,semiz)-by-(exogenous states)
    currdist=max(max(VKrondist,[],1)-min(VKrondist,[],1),[],'all'); % endogenous VFI: the span over (a,semiz), within each exogenous state (semiz transitions depend on d, so semiz is endogenous here) (max and min omit the NaN from -Inf minus -Inf)

    % Use Howards Policy Fn Iteration Improvement (except for first few and last few iterations, as it is not a good idea there)
    if isfinite(currdist) && currdist/vfoptions.tolerance>10 && tempcounter<vfoptions.maxhowards
        Policy=Policy(:); % (d2,aprime(fine)) index for each state (a,semiz,z,e)
        Ftemp=ReturnMatrixfine(Policy+addindexforstatefine); % keep return function of optimal policy for using in Howards
        Policy_d2=rem(Policy-1,N_d2)+1;
        Policy_fine=ceil(Policy/N_d2);
        % Resolve the interpolation to a (lower grid index, weight) pair once, here
        Policy_L1a=ceil((Policy_fine-1)/(n2short+1))-1;
        Policy_lowerind=max(Policy_L1a,0)-vfoptions.maxaprimediff+aprimeshifter(:); % index on the full a_grid
        Policy_lowerprob=1- ((Policy_fine-max(Policy_L1a,0)*(n2short+1))-1)/(n2short+1);
        EVindex=Policy_lowerind+EVcolindex; % [N_a*N_bothz*N_e,N_semiz], index for (aprime lower,semizprime,z) in EVz
        Pdz=pi_semiz(Pindex+N_semiz*N_semiz*(Policy_d2-1)); % [N_a*N_bothz*N_e,N_semiz], pi_semiz(semiz,semizprime,d2) at the optimal d2

        T_E=sparse(repmat(stateind,1,2*N_semiz*N_z*N_e),[Policy_lowerind+greedycolindex,Policy_lowerind+1+greedycolindex],[Policy_lowerprob.*(repmat(Pdz,1,N_z*N_e).*repmat(repelem(pi_z(zind,:),1,N_semiz),1,N_e).*greedyprobe),(1-Policy_lowerprob).*(repmat(Pdz,1,N_z*N_e).*repmat(repelem(pi_z(zind,:),1,N_semiz),1,N_e).*greedyprobe)],N_a*N_bothz*N_e,N_a*N_bothz*N_e); % row (a,semiz,...) to column (aprime,semizprime,...), two aprime points
        % Greedy Howards with -Inf in V: a direct solve is global, so one -Inf in Ftemp gives NaN everywhere, and a finite Ftemp at a
        % state whose policy puts positive weight on a dead state gives a finite V where the truth is -Inf. So solve on the live states
        % only: a state is dead if V is -Inf there or if its policy puts positive weight on a dead state (the closure under T_E);
        % (I-beta*T_E) is block triangular in live-then-dead order, so the live block solves exactly on its own and V is -Inf on the
        % dead set. (CoreInfHorzVFIAlgoTests doPart(11); InfHorzGI_InfNaN_proposal.md, section 8)
        dead=(VKron(:)==-Inf);
        if any(dead)
            newdead=dead;
            while any(newdead)
                newdead=(T_E*double(dead)>0) & ~dead;
                dead=dead | newdead;
            end
            live=~dead;
            N_live=gather(sum(live));
            livemap=cumsum(live);
            [T_Erow,T_Ecol,T_Eval]=find(T_E);
            keep=live(T_Erow) & live(T_Ecol); % a live row has no positive weight on a dead column, so this is just the live rows
            T_E=sparse(livemap(T_Erow(keep)),livemap(T_Ecol(keep)),T_Eval(keep),N_live,N_live);
            VKrontemp=-Inf(numel(Ftemp),1,'gpuArray');
            VKrontemp(live)=(gpuArray.speye(N_live)-DiscountFactorParamsVec*T_E)\Ftemp(live);
            VKron=reshape(VKrontemp,size(VKron));
        else
            VKron=reshape((spI-DiscountFactorParamsVec*T_E)\Ftemp,size(VKron));
        end
    end

    tempcounter=tempcounter+1;
end
% Endogenous VFI: recover V in levels. Once converged, VKron=T(VKronold) (the Howards step is skipped in the last
% iteration) and VKron-VKronold is a function of the exogenous states only, up to the tolerance; call it dexo (the
% mean over (a,semiz) of the finite entries). VKronold+c is the fixed point when c=dexo+beta*E[c'], and V=T(VKronold+c)=VKron+beta*E[c'].
% (semiz is endogenous here: its transitions depend on d, so only z and e are exogenous.)
szVKron=size(VKron);
VKrondist=reshape(VKron,[N_a*N_semiz,numel(VKron)/(N_a*N_semiz)])-reshape(VKronold,[N_a*N_semiz,numel(VKronold)/(N_a*N_semiz)]);
finitedist=isfinite(VKrondist);
VKrondist(~finitedist)=0;
dexo=sum(VKrondist,1)./max(sum(finitedist,1),1); % 1-by-(z,e), zero where there is no finite entry
% e is iid, so E[c'|z]=pi_z*cbar where cbar(z)=sum_e pi_e(e)*c(z,e), and cbar solves cbar=dexo*pi_e+beta*pi_z*cbar
cbar=(eye(N_z,'gpuArray')-DiscountFactorParamsVec*pi_z)\(reshape(dexo,[N_z,N_e])*pi_e); % z-by-1
VKron=reshape(reshape(VKron,[N_a*N_semiz,N_z,N_e])+DiscountFactorParamsVec*(pi_z*cbar)',szVKron); % the 1-by-z autoexpands over a and e

%% Switch policy to d2, lower grid index and L2 index (aprime is currently index on fine grid)
Policy=Policy(:);
Policy_d2=rem(Policy-1,N_d2)+1;
fineindex=ceil(Policy/N_d2);
L1a=ceil((fineindex-1)/(n2short+1))-1;  % this ranges -1:0:2*vfoptions.maxaprimediff-1
L1=max(L1a,0)-vfoptions.maxaprimediff+aprimeshifter(:); % lower grid point index on the full grid
L1intermediate=max(L1a,0)+1; % lower grid point index (on the small grid, in form so we can get L2)
L2=fineindex-(L1intermediate-1)*(n2short+1); % L2 index

Policy=zeros(4,N_a,N_bothz,N_e,'gpuArray'); % [d2; aprime lower; L2; L2flag]
Policy(1,:,:,:)=reshape(Policy_d2,[1,N_a,N_bothz,N_e]);
Policy(2,:,:,:)=reshape(L1,[1,N_a,N_bothz,N_e]);
Policy(3,:,:,:)=reshape(L2,[1,N_a,N_bothz,N_e]);

% L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper), at the optimal d2
fineindex_lower=(L1intermediate-1)*(n2short+1)+1; % fine pos of lower coarse for chosen L1 segment
fineindex_upper=L1intermediate*(n2short+1)+1; % fine pos of upper coarse
isInfLower=(ReturnMatrixfine(Policy_d2+N_d2*(fineindex_lower-1)+addindexforstatefine)==-Inf);
isInfUpper=(ReturnMatrixfine(Policy_d2+N_d2*(fineindex_upper-1)+addindexforstatefine)==-Inf);
inInterior=(L2>=2) & (L2<=n2short+1);
Policy(4,:,:,:)=reshape(2+(inInterior & isInfLower)-(inInterior & isInfUpper),[1,N_a,N_bothz,N_e]);

if currdist > vfoptions.tolerance
    warning(['Value fn iteration has stopped due to reaching the maximum number of iterations ', ...
             '(not due to convergence); can be set by vfoptions.maxiter. ', ...
             'Last currdist = %.16g; tolerance = %.16g.'], ...
             currdist, vfoptions.tolerance)
end

end
