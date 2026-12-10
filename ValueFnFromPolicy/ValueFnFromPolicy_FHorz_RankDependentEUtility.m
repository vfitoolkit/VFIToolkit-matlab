function V=ValueFnFromPolicy_FHorz_RankDependentEUtility(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_gridvals_J,pi_z_J,ReturnFn,Parameters,DiscountFactorParamNames,vfoptions)
% Rank-dependent expected utility variant of ValueFnFromPolicy_FHorz: values the given Policy when
% the continuation EV uses decision weights from the probability weighting function
% vfoptions.probweightingFn (same convention as the RankDepEU raws: for each aprime the next
% period outcomes are ranked best to worst, the decision weights are differences of w evaluated
% at the decumulative probabilities; with an iid e the outcomes are the joint (zprime,eprime)).
% ValueFnFromPolicy_FHorz already ran ExogShockSetup_FHorz, so z_gridvals_J, pi_z_J and
% vfoptions.e_gridvals_J/pi_e_J are taken as given here.
%
% The gridinterplayer==1 case mirrors ValueFnFromPolicy_FHorz_GI: the rank-dependent EV is
% computed on the aprime grid, and then read at the two adjacent aprime grid points with the L2
% weights (same as the RankDepEU GI raws, which interpolate the rank-dependent EV over aprime).

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(vfoptions.n_e);

if N_z==0 && N_e==0
    error('Cannot use RankDependentEUtility without any shocks (there is no lottery to weight); you have n_z=0 and no e variables')
end
if ~isfield(vfoptions,'probweightingFn')
    error('When using vfoptions.exoticpreferences=RankDependentEUtility you must declare the probability weighting function vfoptions.probweightingFn')
end
if isfield(vfoptions,'residualasset') && vfoptions.residualasset==1
    if length(n_a)>2
        error('RankDependentEUtility with a residual asset is not yet implemented for more than one standard endogenous state (you have length(n_a)>2, the last being the residual asset)')
    end
    if prod(vfoptions.n_semiz)>0
        error('RankDependentEUtility is not implemented for semi-exogenous states (vfoptions.n_semiz)')
    end
    V=ValueFnFromPolicy_FHorz_ResidAsset_RankDepEU(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_gridvals_J,pi_z_J,ReturnFn,Parameters,DiscountFactorParamNames,vfoptions);
    return
end
if ~isscalar(n_a)
    error('RankDependentEUtility is not yet implemented for more than one endogenous state (you have length(n_a)>1)')
end
if prod(vfoptions.n_semiz)>0
    error('RankDependentEUtility is not implemented for semi-exogenous states (vfoptions.n_semiz)')
end
if vfoptions.riskyasset==1
    error('RankDependentEUtility is not implemented for riskyasset')
end

%% Implement new way of handling ReturnFn inputs
ReturnFnParamNames=ReturnFnParamNamesFn(ReturnFn,n_d,n_a,n_z,N_j,vfoptions,Parameters);

%% The probability weighting function parameter names
temp=getAnonymousFnInputNames(vfoptions.probweightingFn);
if length(temp)>1
    probweightingFnParamNames={temp{2:end}}; % the first input is always the probability
else
    probweightingFnParamNames={};
end

%%
a_gridvals=CreateGridvals(n_a,a_grid,1);

%%
if vfoptions.gridinterplayer==1
    % Slot index for the aprime lower index in the gridinterplayer==1 Kron'd Policy
    index_a1=1+(N_d>0); % 1 if no d, 2 if d

    if N_z==0 && N_e>0

        PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1); % PolicyInd2Val auto-adds vfoptions.n_e
        l_daprime=size(PolicyValues,1);
        PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]); %[N_a,N_e,l_d+l_a,N_j]
        PolicyIndexesKron=KronPolicyIndexes_forValueFnFromPolicy(Policy, n_d, n_a, vfoptions.n_e, N_j, vfoptions); % rows: alower (=index_a1), L2 (=end). L2flag dropped by Kron.

        alower=reshape(PolicyIndexesKron(index_a1,:,:,:),[N_a,N_e,N_j]);
        L2=reshape(PolicyIndexesKron(end,:,:,:),[N_a,N_e,N_j]);
        PolicyProbs=zeros(N_a,N_e,N_j,2,'gpuArray');
        PolicyProbs(:,:,:,2)=(L2-1)/(vfoptions.ngridinterp+1);
        PolicyProbs(:,:,:,1)=1-PolicyProbs(:,:,:,2);

        %% Calculate the Value Fn by backward iteration
        V=zeros(N_a,N_e,N_j,'gpuArray');

        for reverse_j=0:N_j-1
            jj=N_j-reverse_j;

            FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
            FofPolicy_jj=EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell,PolicyValuesPermute(:,:,:,jj),l_daprime,n_a,vfoptions.n_e,a_gridvals,vfoptions.e_gridvals_J(:,:,jj));

            if jj==N_j
                V(:,:,jj)=FofPolicy_jj;
            else
                beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));
                % Rank-dependent EV over eprime, for each aprime
                ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,probweightingFnParamNames,jj);
                EVpre=V(:,:,jj+1); % (aprime,eprime)
                EVinf=(EVpre==-Inf);
                EVfin=EVpre;
                EVfin(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                [EVsort,rankindex]=sort(EVfin,2,'descend'); % (aprime,rank), best to worst
                pi_next=vfoptions.pi_e_J(:,jj+1); % (eprime,1)
                pi_sort=reshape(pi_next(rankindex(:)),[N_a,N_e]); % (aprime,rank)
                pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
                pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
                pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one (w has infinite slope at one for some weighting fns)
                W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
                decisionweights=diff(cat(2,zeros(N_a,1,'gpuArray'),W_decum),1,2);
                decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
                EVnext=sum(decisionweights.*EVsort,2); % (aprime,1)
                EVnext((EVinf*(pi_next>0))>0)=-Inf; % exact -Inf restoration
                % Look up EV at lower & upper aprime with the L2 weights
                EVlower=reshape(EVnext(alower(:,:,jj)),[N_a,N_e]);
                EVupper=reshape(EVnext(alower(:,:,jj)+1),[N_a,N_e]);
                EVnextAtPolicy=PolicyProbs(:,:,jj,1).*EVlower+PolicyProbs(:,:,jj,2).*EVupper;
                EVnextAtPolicy(isnan(EVnextAtPolicy))=0; % zero corner weights times -Inf next-states give NaN
                V(:,:,jj)=FofPolicy_jj+beta*EVnextAtPolicy;
            end
        end

        V=reshape(V,[n_a,vfoptions.n_e,N_j]);

    elseif N_z>0 && N_e==0

        PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1);
        l_daprime=size(PolicyValues,1);
        PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]); %[N_a,N_z,l_d+l_a,N_j]
        PolicyIndexesKron=KronPolicyIndexes_forValueFnFromPolicy(Policy, n_d, n_a, n_z, N_j, vfoptions); % rows: alower (=index_a1), L2 (=end). L2flag dropped by Kron.

        alower=reshape(PolicyIndexesKron(index_a1,:,:,:),[N_a,N_z,N_j]);
        L2=reshape(PolicyIndexesKron(end,:,:,:),[N_a,N_z,N_j]);
        PolicyProbs=zeros(N_a,N_z,N_j,2,'gpuArray');
        PolicyProbs(:,:,:,2)=(L2-1)/(vfoptions.ngridinterp+1);
        PolicyProbs(:,:,:,1)=1-PolicyProbs(:,:,:,2);

        %% Calculate the Value Fn by backward iteration
        V=zeros(N_a,N_z,N_j,'gpuArray');

        for reverse_j=0:N_j-1
            jj=N_j-reverse_j;

            FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
            FofPolicy_jj=EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell,PolicyValuesPermute(:,:,:,jj),l_daprime,n_a,n_z,a_gridvals,z_gridvals_J(:,:,jj));

            if jj==N_j
                V(:,:,jj)=FofPolicy_jj;
            else
                beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));
                % Rank-dependent EV over zprime, for each (aprime,z)
                ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,probweightingFnParamNames,jj);
                EVpre=V(:,:,jj+1); % (aprime,zprime)
                EVinf=(EVpre==-Inf);
                EVfin=EVpre;
                EVfin(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                [EVsort,rankindex]=sort(EVfin,2,'descend'); % (aprime,rank), best to worst
                pi_next=pi_z_J(:,:,jj)'; % (zprime,z)
                pi_sort=reshape(pi_next(rankindex(:),:),[N_a,N_z,N_z]); % (aprime,rank,z)
                pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
                pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
                pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one (w has infinite slope at one for some weighting fns)
                W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
                decisionweights=diff(cat(2,zeros(N_a,1,N_z,'gpuArray'),W_decum),1,2);
                decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
                EVnext=reshape(sum(decisionweights.*EVsort,2),[N_a,N_z]); % (aprime,z)
                EVnext((EVinf*(pi_next>0))>0)=-Inf; % exact -Inf restoration
                % Look up EV at (alower(a,z), z) and (alower+1, z) with the L2 weights
                zidxoffset=N_a*gpuArray(0:N_z-1); % (1, N_z)
                lower_lin=alower(:,:,jj)+zidxoffset;
                EVnextAtPolicy=PolicyProbs(:,:,jj,1).*EVnext(lower_lin)+PolicyProbs(:,:,jj,2).*EVnext(lower_lin+1);
                EVnextAtPolicy(isnan(EVnextAtPolicy))=0; % zero corner weights times -Inf next-states give NaN
                V(:,:,jj)=FofPolicy_jj+beta*EVnextAtPolicy;
            end
        end

        V=reshape(V,[n_a,n_z,N_j]);

    elseif N_z>0 && N_e>0

        PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1); % PolicyInd2Val auto-adds vfoptions.n_e
        l_daprime=size(PolicyValues,1);
        PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]); % [N_a,N_z*N_e,l_daprime,N_j] — keep shock dim combined for EvalFnOnAgentDist_Grid
        PolicyIndexesKron=KronPolicyIndexes_forValueFnFromPolicy(Policy, n_d, n_a, [n_z,vfoptions.n_e], N_j, vfoptions); % rows: alower (=index_a1), L2 (=end). L2flag dropped by Kron.

        alower=reshape(PolicyIndexesKron(index_a1,:,:,:),[N_a,N_z,N_e,N_j]);
        L2=reshape(PolicyIndexesKron(end,:,:,:),[N_a,N_z,N_e,N_j]);
        PolicyProbs=zeros(N_a,N_z,N_e,N_j,2,'gpuArray');
        PolicyProbs(:,:,:,:,2)=(L2-1)/(vfoptions.ngridinterp+1);
        PolicyProbs(:,:,:,:,1)=1-PolicyProbs(:,:,:,:,2);

        %% Calculate the Value Fn by backward iteration
        V=zeros(N_a,N_z,N_e,N_j,'gpuArray');

        for reverse_j=0:N_j-1
            jj=N_j-reverse_j;

            FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
            FofPolicy_jj=reshape(EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell,PolicyValuesPermute(:,:,:,jj),l_daprime,n_a,[n_z,vfoptions.n_e],a_gridvals,[repmat(z_gridvals_J(:,:,jj),N_e,1), repelem(vfoptions.e_gridvals_J(:,:,jj),N_z,1)]),[N_a,N_z,N_e]);

            if jj==N_j
                V(:,:,:,jj)=FofPolicy_jj;
            else
                beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));
                % Rank-dependent EV over the joint (zprime,eprime), for each (aprime,z)
                ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,probweightingFnParamNames,jj);
                EVpre=reshape(V(:,:,:,jj+1),[N_a,N_z*N_e]); % (aprime,(zprime,eprime))
                EVinf=(EVpre==-Inf);
                EVfin=EVpre;
                EVfin(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                [EVsort,rankindex]=sort(EVfin,2,'descend'); % (aprime,rank), best to worst
                pi_next=kron(vfoptions.pi_e_J(:,jj+1)',pi_z_J(:,:,jj))'; % ((zprime,eprime),z)
                pi_sort=reshape(pi_next(rankindex(:),:),[N_a,N_z*N_e,N_z]); % (aprime,rank,z)
                pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
                pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
                pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one (w has infinite slope at one for some weighting fns)
                W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
                decisionweights=diff(cat(2,zeros(N_a,1,N_z,'gpuArray'),W_decum),1,2);
                decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
                EVnext=reshape(sum(decisionweights.*EVsort,2),[N_a,N_z]); % (aprime,z)
                EVnext((EVinf*(pi_next>0))>0)=-Inf; % exact -Inf restoration
                % For each (a, z, e), look up EV at (alower(a,z,e), z) and (alower+1, z)
                zidxoffset=N_a*gpuArray(0:N_z-1); % (1, N_z)
                lower_lin=alower(:,:,:,jj)+zidxoffset; % (N_a, N_z, N_e) — broadcasting
                EVnextAtPolicy=PolicyProbs(:,:,:,jj,1).*EVnext(lower_lin)+PolicyProbs(:,:,:,jj,2).*EVnext(lower_lin+1);
                EVnextAtPolicy(isnan(EVnextAtPolicy))=0; % zero corner weights times -Inf next-states give NaN
                V(:,:,:,jj)=FofPolicy_jj+beta*EVnextAtPolicy;
            end
        end

        V=reshape(V,[n_a,n_z,vfoptions.n_e,N_j]);
    end

else % no grid interpolation layer

    if N_z==0 && N_e>0

        PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1); % PolicyInd2Val auto-adds vfoptions.n_e
        l_daprime=size(PolicyValues,1);
        PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]); %[N_a,N_e,l_d+l_a,N_j]
        % The following will also be needed to calculate the expectation of next period value fn, evaluated based on the policy.
        PolicyIndexesKron=KronPolicyIndexes_forValueFnFromPolicy(Policy, n_d, n_a, vfoptions.n_e, N_j, vfoptions);

        %% Calculate the Value Fn by backward iteration
        V=zeros(N_a,N_e,N_j,'gpuArray');

        for reverse_j=0:N_j-1
            jj=N_j-reverse_j; % current period, counts backwards from J-1

            % Evaluate Return Fn
            FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
            FofPolicy_jj=EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell,PolicyValuesPermute(:,:,:,jj),l_daprime,n_a,vfoptions.n_e,a_gridvals,vfoptions.e_gridvals_J(:,:,jj));

            if jj==N_j
                V(:,:,jj)=FofPolicy_jj;
            else
                beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));
                % Rank-dependent EV over eprime, for each aprime
                ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,probweightingFnParamNames,jj);
                EVpre=V(:,:,jj+1); % (aprime,eprime)
                EVinf=(EVpre==-Inf);
                EVfin=EVpre;
                EVfin(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                [EVsort,rankindex]=sort(EVfin,2,'descend'); % (aprime,rank), best to worst
                pi_next=vfoptions.pi_e_J(:,jj+1); % (eprime,1)
                pi_sort=reshape(pi_next(rankindex(:)),[N_a,N_e]); % (aprime,rank)
                pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
                pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
                pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one (w has infinite slope at one for some weighting fns)
                W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
                decisionweights=diff(cat(2,zeros(N_a,1,'gpuArray'),W_decum),1,2);
                decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
                EVnext=sum(decisionweights.*EVsort,2); % (aprime,1)
                EVnext((EVinf*(pi_next>0))>0)=-Inf; % exact -Inf restoration

                if N_d==0
                    optaprime=PolicyIndexesKron(1,:,:,jj);
                else
                    optaprime=shiftdim(PolicyIndexesKron(2,:,:,jj),1);
                end

                % e is iid -> EVnext shape [N_a,1] depends only on aprime
                EVnextOfPolicy=EVnext(reshape(optaprime,[N_a*N_e,1]));

                V(:,:,jj)=FofPolicy_jj+beta*reshape(EVnextOfPolicy,[N_a,N_e]);
            end
        end

        %Transforming Value Fn out of Kronecker Form
        V=reshape(V,[n_a,vfoptions.n_e,N_j]);

    elseif N_z>0 && N_e==0

        PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1);
        l_daprime=size(PolicyValues,1);
        PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]); %[N_a,N_z,l_d+l_a,N_j]
        % The following will also be needed to calculate the expectation of next period value fn, evaluated based on the policy.
        PolicyIndexesKron=KronPolicyIndexes_forValueFnFromPolicy(Policy, n_d, n_a, n_z, N_j, vfoptions);

        %% Calculate the Value Fn by backward iteration
        V=zeros(N_a,N_z,N_j,'gpuArray');

        for reverse_j=0:N_j-1
            jj=N_j-reverse_j; % current period, counts backwards from J-1

            % Evaluate Return Fn
            FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
            FofPolicy_jj=EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell,PolicyValuesPermute(:,:,:,jj),l_daprime,n_a,n_z,a_gridvals,z_gridvals_J(:,:,jj));

            if jj==N_j
                V(:,:,jj)=FofPolicy_jj;
            else
                beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));
                % Rank-dependent EV over zprime, for each (aprime,z)
                ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,probweightingFnParamNames,jj);
                EVpre=V(:,:,jj+1); % (aprime,zprime)
                EVinf=(EVpre==-Inf);
                EVfin=EVpre;
                EVfin(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                [EVsort,rankindex]=sort(EVfin,2,'descend'); % (aprime,rank), best to worst
                pi_next=pi_z_J(:,:,jj)'; % (zprime,z)
                pi_sort=reshape(pi_next(rankindex(:),:),[N_a,N_z,N_z]); % (aprime,rank,z)
                pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
                pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
                pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one (w has infinite slope at one for some weighting fns)
                W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
                decisionweights=diff(cat(2,zeros(N_a,1,N_z,'gpuArray'),W_decum),1,2);
                decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
                EVnext=reshape(sum(decisionweights.*EVsort,2),[N_a,N_z]); % (aprime,z)
                EVnext((EVinf*(pi_next>0))>0)=-Inf; % exact -Inf restoration

                if N_d==0
                    optaprime=PolicyIndexesKron(1,:,:,jj);
                else
                    optaprime=shiftdim(PolicyIndexesKron(2,:,:,jj),1);
                end

                aprimez_index=reshape(optaprime,[N_a*N_z,1])+N_a*(kron((1:1:N_z)',ones(N_a,1,'gpuArray'))-1); % N_a*(z_index-1), but just with lots of kron

                EVnextOfPolicy=EVnext(aprimez_index);

                V(:,:,jj)=FofPolicy_jj+beta*reshape(EVnextOfPolicy,[N_a,N_z]);
            end
        end

        %Transforming Value Fn out of Kronecker Form
        V=reshape(V,[n_a,n_z,N_j]);

    elseif N_z>0 && N_e>0

        PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1); % PolicyInd2Val auto-adds vfoptions.n_e
        l_daprime=size(PolicyValues,1);
        PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]); % [N_a,N_z*N_e,l_d+l_a,N_j] — keep shock dim combined for EvalFnOnAgentDist_Grid
        % The following will also be needed to calculate the expectation of next period value fn, evaluated based on the policy.
        PolicyIndexesKron=KronPolicyIndexes_forValueFnFromPolicy(Policy, n_d, n_a, [n_z,vfoptions.n_e], N_j, vfoptions);

        %% Calculate the Value Fn by backward iteration
        V=zeros(N_a,N_z,N_e,N_j,'gpuArray');

        for reverse_j=0:N_j-1
            jj=N_j-reverse_j; % current period, counts backwards from J-1

            % Evaluate Return Fn
            FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
            FofPolicy_jj=reshape(EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell,PolicyValuesPermute(:,:,:,jj),l_daprime,n_a,[n_z,vfoptions.n_e],a_gridvals,[repmat(z_gridvals_J(:,:,jj),N_e,1), repelem(vfoptions.e_gridvals_J(:,:,jj),N_z,1)]),[N_a,N_z,N_e]);

            if jj==N_j
                V(:,:,:,jj)=FofPolicy_jj;
            else
                beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));
                % Rank-dependent EV over the joint (zprime,eprime), for each (aprime,z)
                ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,probweightingFnParamNames,jj);
                EVpre=reshape(V(:,:,:,jj+1),[N_a,N_z*N_e]); % (aprime,(zprime,eprime))
                EVinf=(EVpre==-Inf);
                EVfin=EVpre;
                EVfin(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                [EVsort,rankindex]=sort(EVfin,2,'descend'); % (aprime,rank), best to worst
                pi_next=kron(vfoptions.pi_e_J(:,jj+1)',pi_z_J(:,:,jj))'; % ((zprime,eprime),z)
                pi_sort=reshape(pi_next(rankindex(:),:),[N_a,N_z*N_e,N_z]); % (aprime,rank,z)
                pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
                pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
                pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one (w has infinite slope at one for some weighting fns)
                W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
                decisionweights=diff(cat(2,zeros(N_a,1,N_z,'gpuArray'),W_decum),1,2);
                decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
                EVnext=reshape(sum(decisionweights.*EVsort,2),[N_a,N_z]); % (aprime,z)
                EVnext((EVinf*(pi_next>0))>0)=-Inf; % exact -Inf restoration

                if N_d==0
                    optaprime=PolicyIndexesKron(1,:,:,jj);
                else
                    optaprime=shiftdim(PolicyIndexesKron(2,:,:,jj),1);
                end

                aprimez_index=reshape(optaprime,[N_a*N_z*N_e,1])+N_a*(kron(kron(ones(N_e,1,'gpuArray'),(1:1:N_z)'),ones(N_a,1,'gpuArray'))-1); % N_a*(z_index-1), but just with lots of kron

                EVnextOfPolicy=EVnext(aprimez_index);

                V(:,:,:,jj)=FofPolicy_jj+beta*reshape(EVnextOfPolicy,[N_a,N_z,N_e]);
            end

        end

        % Transforming Value Fn out of Kronecker Form
        V=reshape(V,[n_a,n_z,vfoptions.n_e,N_j]);
    end

end

end
