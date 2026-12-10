function  [V,Policy]=ValueFnIter_FHorz_RankDepEU_nod_noz_e_raw(n_a, n_e, N_j, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% Rank-dependent expected utility: the continuation EV uses decision weights from the probability weighting function, vfoptions.probweightingFn,
% applied to the decumulative probabilities of the next period outcomes ranked from best to worst.
% Note: have no z variable, do have e variables

N_a=prod(n_a);
N_e=prod(n_e);

V=zeros(N_a,N_e,N_j,'gpuArray');
Policy=zeros(1,N_a,N_e,N_j,'gpuArray'); % no d variable


%%
if vfoptions.lowmemory==0
    % Parallel over all e

    %% N_j
    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, N_j);

    pi_e_J=shiftdim(pi_e_J,-1); % Move to second dimensionfor e_c=1:n_e (normally -2, but no z so -1)

    if ~isfield(vfoptions,'V_Jplus1')
        ReturnMatrix=CreateReturnFnMatrix_Disc(ReturnFn, 0, n_a, n_e, 0, a_grid, e_gridvals_J(:,:,N_j), ReturnFnParamsCell,0); % Because no z, can treat e like z and call Par2 rather than Par2e
        % Calc the max and it's index
        [Vtemp,maxindex]=max(ReturnMatrix,[],1);
        V(:,:,N_j)=Vtemp;
        Policy(1,:,:,N_j)=maxindex;
    else
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        EVpre=reshape(vfoptions.V_Jplus1,[N_a,N_e]); % Using V_Jplus1
        % Rank-dependent expected utility: rank the next period outcomes from best to worst (for each aprime), the decision
        % weights are then differences of the probability weighting function evaluated at the decumulative probabilities
        ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,vfoptions.probweightingFnParamNames,N_j);
        EVinf=(EVpre==-Inf);
        EVfin=EVpre;
        EVfin(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        [EVsort,rankindex]=sort(EVfin,2,'descend'); % (aprime,rank), best to worst
        pi_next=reshape(pi_e_J(1,:,N_j+1),[N_e,1]); % (eprime,1)
        pi_sort=reshape(pi_next(rankindex(:)),[N_a,N_e]); % (aprime,rank)
        pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
        pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
        pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one (w has infinite slope at one for some weighting fns)
        W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
        decisionweights=diff(cat(2,zeros(N_a,1,'gpuArray'),W_decum),1,2);
        decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
        EV=sum(decisionweights.*EVsort,2); % (aprime,1)
        EV((EVinf*(pi_next>0))>0)=-Inf; % exact -Inf restoration

        ReturnMatrix=CreateReturnFnMatrix_Disc(ReturnFn, 0, n_a, n_e, 0, a_grid, e_gridvals_J(:,:,N_j), ReturnFnParamsCell,0);

        entireRHS=ReturnMatrix+DiscountFactorParamsVec*EV; % autofill a&e in EV

        % Calc the max and it's index
        [Vtemp,maxindex]=max(entireRHS,[],1);

        V(:,:,N_j)=shiftdim(Vtemp,1);
        Policy(1,:,:,N_j)=shiftdim(maxindex,1);
    end


    %% Loop backward over age
    for reverse_j=1:N_j-1
        jj=N_j-reverse_j;

        if vfoptions.verbose==1
            fprintf('Finite horizon: %i of %i (counting backwards to 1) \n',jj, N_j)
        end

        % Create a vector containing all the return function parameters (in order)
        ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        EVpre=V(:,:,jj+1);
        % Rank-dependent expected utility: rank the next period outcomes from best to worst (for each aprime), the decision
        % weights are then differences of the probability weighting function evaluated at the decumulative probabilities
        ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,vfoptions.probweightingFnParamNames,jj);
        EVinf=(EVpre==-Inf);
        EVfin=EVpre;
        EVfin(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        [EVsort,rankindex]=sort(EVfin,2,'descend'); % (aprime,rank), best to worst
        pi_next=reshape(pi_e_J(1,:,jj+1),[N_e,1]); % (eprime,1)
        pi_sort=reshape(pi_next(rankindex(:)),[N_a,N_e]); % (aprime,rank)
        pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
        pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
        pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one (w has infinite slope at one for some weighting fns)
        W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
        decisionweights=diff(cat(2,zeros(N_a,1,'gpuArray'),W_decum),1,2);
        decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
        EV=sum(decisionweights.*EVsort,2); % (aprime,1)
        EV((EVinf*(pi_next>0))>0)=-Inf; % exact -Inf restoration

        ReturnMatrix=CreateReturnFnMatrix_Disc(ReturnFn, 0, n_a, n_e, 0, a_grid, e_gridvals_J(:,:,jj), ReturnFnParamsCell,0);

        entireRHS=ReturnMatrix+DiscountFactorParamsVec*EV; % autofill a&e in EV

        % Calc the max and it's index
        [Vtemp,maxindex]=max(entireRHS,[],1);

        V(:,:,jj)=shiftdim(Vtemp,1);
        Policy(1,:,:,jj)=shiftdim(maxindex,1);
    end
elseif vfoptions.lowmemory==1
    %% Loop over all e
    special_n_e=ones(1,length(n_e));

    %% N_j
    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, N_j);

    pi_e_J=shiftdim(pi_e_J,-1); % Move to second dimension (normally -2, but no z so -1)

    if ~isfield(vfoptions,'V_Jplus1')
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            ReturnMatrix_e=CreateReturnFnMatrix_Disc(ReturnFn, 0, n_a, special_n_e, 0, a_grid, e_val, ReturnFnParamsCell,0); % Because no z, can treat e like z and call Par2 rather than Par2e
            % Calc the max and it's index
            [Vtemp,maxindex]=max(ReturnMatrix_e,[],1);
            V(:,e_c,N_j)=Vtemp;
            Policy(1,:,e_c,N_j)=maxindex;
        end
    else
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        EVpre=reshape(vfoptions.V_Jplus1,[N_a,N_e]);    % First, switch V_Jplus1 into Kron form
        % Rank-dependent expected utility: rank the next period outcomes from best to worst (for each aprime), the decision
        % weights are then differences of the probability weighting function evaluated at the decumulative probabilities
        ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,vfoptions.probweightingFnParamNames,N_j);
        EVinf=(EVpre==-Inf);
        EVfin=EVpre;
        EVfin(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        [EVsort,rankindex]=sort(EVfin,2,'descend'); % (aprime,rank), best to worst
        pi_next=reshape(pi_e_J(1,:,N_j+1),[N_e,1]); % (eprime,1)
        pi_sort=reshape(pi_next(rankindex(:)),[N_a,N_e]); % (aprime,rank)
        pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
        pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
        pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one (w has infinite slope at one for some weighting fns)
        W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
        decisionweights=diff(cat(2,zeros(N_a,1,'gpuArray'),W_decum),1,2);
        decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
        EV=sum(decisionweights.*EVsort,2); % (aprime,1)
        EV((EVinf*(pi_next>0))>0)=-Inf; % exact -Inf restoration

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            ReturnMatrix_e=CreateReturnFnMatrix_Disc(ReturnFn, 0, n_a, special_n_e, 0, a_grid, e_val, ReturnFnParamsCell,0);

            entireRHS_e=ReturnMatrix_e+DiscountFactorParamsVec*EV; % autofill a in EV

            % Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS_e,[],1);

            V(:,e_c,N_j)=shiftdim(Vtemp,1);
            Policy(1,:,e_c,N_j)=shiftdim(maxindex,1);
        end
    end

    %% Loop backward over age
    for reverse_j=1:N_j-1
        jj=N_j-reverse_j;

        if vfoptions.verbose==1
            fprintf('Finite horizon: %i of %i (counting backwards to 1) \n',jj, N_j)
        end

        % Create a vector containing all the return function parameters (in order)
        ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        EVpre=V(:,:,jj+1);
        % Rank-dependent expected utility: rank the next period outcomes from best to worst (for each aprime), the decision
        % weights are then differences of the probability weighting function evaluated at the decumulative probabilities
        ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,vfoptions.probweightingFnParamNames,jj);
        EVinf=(EVpre==-Inf);
        EVfin=EVpre;
        EVfin(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        [EVsort,rankindex]=sort(EVfin,2,'descend'); % (aprime,rank), best to worst
        pi_next=reshape(pi_e_J(1,:,jj+1),[N_e,1]); % (eprime,1)
        pi_sort=reshape(pi_next(rankindex(:)),[N_a,N_e]); % (aprime,rank)
        pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
        pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
        pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one (w has infinite slope at one for some weighting fns)
        W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
        decisionweights=diff(cat(2,zeros(N_a,1,'gpuArray'),W_decum),1,2);
        decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
        EV=sum(decisionweights.*EVsort,2); % (aprime,1)
        EV((EVinf*(pi_next>0))>0)=-Inf; % exact -Inf restoration

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            ReturnMatrix_e=CreateReturnFnMatrix_Disc(ReturnFn, 0, n_a, special_n_e, 0, a_grid, e_val, ReturnFnParamsCell,0);

            entireRHS_e=ReturnMatrix_e+DiscountFactorParamsVec*EV; % autofill a in EV

            % Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS_e,[],1);

            V(:,e_c,jj)=shiftdim(Vtemp,1);
            Policy(1,:,e_c,jj)=shiftdim(maxindex,1);
        end
    end
end


end
