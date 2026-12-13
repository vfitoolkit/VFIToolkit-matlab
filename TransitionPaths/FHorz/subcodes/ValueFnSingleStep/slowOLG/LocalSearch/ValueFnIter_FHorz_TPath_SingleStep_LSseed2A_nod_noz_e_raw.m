function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_LSseed2A_nod_noz_e_raw(V,n_a,n_e,N_j, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% THE SEED SWEEP with TWO endogenous states, finite horizon, slowOLG, without a d, no z, an iid e and without
% the grid interpolation layer. An UNRESTRICTED sweep that also returns the a1prime argmax FOR EACH a2prime,
% [N_a2,N_a,N_e,N_j], which is what vfoptions.localsearch needs as its reference. Reached only through
% vfoptions.localsearchseed, which Step1 sets on the standard sweeps of a localsearch solve.
%
% It has to agree with ValueFnIter_FHorz_TPath_SingleStep_nod_noz_e_raw (n_a=[n_a1,n_a2]): same search set,
% same arithmetic, so V is bit-identical. That raw folds (a1prime,a2prime) and takes one max; this uses the
% UNFOLDED DC2A_nod level 1 return matrix with e in z's place, (a1prime,a2prime,a1,a2,e), and maxes over
% a1prime first, then over a2prime. TIE-BREAKING IS THE ONE DIFFERENCE.
% j=N_j uses EV=0. R+0 is R exactly, so V still agrees bit for bit with the folded raw.

N_a=prod(n_a);
N_e=prod(n_e);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% lowmemory=1 loops over e, as the nod_noz_e raw does: a seed is a full sweep, and lowmemory is honoured on
% full sweeps (it is reached with lowmemory>0 by transpathoptions.fastOLG=2, whose full sweeps are slowOLG; the
% restricted sweeps ignore it, the dispatchers zero it). Each e slice is the lowmemory=0 arithmetic on that
% slice, with the same DC2A_nod level 1 creator (e in z's place), so V, Policy and the reference are unchanged.
if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory>=2
    error('vfoptions.lowmemory=K not supported for ValueFnIter_FHorz_TPath_SingleStep_LSseed2A_nod_noz_e_raw')
end

Policy=zeros(N_a,N_e,N_j,'gpuArray');
aprimeReferencePolicyNew=zeros(N_a2,N_a,N_e,N_j,'gpuArray');

Vnext=sum(V.*shiftdim(pi_e_J,-1),2); % Take expectations over e: Vnext(...,jj+1) is read for current age jj, so weight V at age jj+1 by pi_e_J(:,jj+1), the distribution of the e realized in period jj+1; first column is never read

%% Iterate backwards through j, starting from j=N_j
for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);

    if jj<N_j
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        EV=Vnext(:,1,jj+1); % [N_a,1]
        EV=reshape(EV,[N_a1,N_a2]);
    end

    if vfoptions.lowmemory==0

        % DC2A_nod level 1 keeps a1prime and a2prime in separate dimensions, (a1prime,a2prime,a1,a2,e), which is
        % what the per-a2prime max below needs. No z, so e is passed in z's place (as GI2A_nod_noz_e does).
        ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_nod(ReturnFn,n_e,a1_grid,a2_grid,a1_grid,a2_grid,e_gridvals_J(:,:,jj),ReturnFnParamsCell,1);
        if jj==N_j
            % terminal age has no continuation in TPath
            entireRHS=ReturnMatrix;
        else
            entireRHS=ReturnMatrix+DiscountFactorParamsVec*EV; % EV is (a1prime,a2prime), dims 1 and 2
        end

        % Two maxima. The first is over a1prime FOR EACH a2prime and is the whole point of this raw.
        [Va2,offset1]=max(entireRHS,[],1);                                % [1,N_a2,N_a1,N_a2,N_e]
        % No window here, so the argmax is already a grid index in [1,N_a1]
        a1primeRefNew_j=reshape(offset1,[N_a2,N_a,N_e]);
        aprimeReferencePolicyNew(:,:,:,jj)=a1primeRefNew_j;

        [Vtemp,a2primestar]=max(reshape(Va2,[N_a2,N_a,N_e]),[],1);       % [1,N_a,N_e]
        V(:,:,jj)=reshape(Vtemp,[N_a,N_e]);
        a2primestar=reshape(a2primestar,[N_a,N_e]);

        % a1prime at the chosen a2prime. Reshaped because a vector indexed by a vector takes the SOURCE's
        % orientation.
        a1primestar=reshape(a1primeRefNew_j(a2primestar+N_a2*(0:1:N_a-1)'+N_a2*N_a*(0:1:N_e-1)),[N_a,N_e]); % [N_a,N_e]

        % The aprime index, aprime=(a1prime,a2prime) with a1prime fastest, as the folded raw
        Policy(:,:,jj)=a1primestar+N_a1*(a2primestar-1);

    elseif vfoptions.lowmemory==1

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            % The same DC2A_nod level 1 creator on this e, e in z's place: (a1prime,a2prime,a1,a2)
            ReturnMatrix_e=CreateReturnFnMatrix_Disc_DC2A_nod(ReturnFn,special_n_e,a1_grid,a2_grid,a1_grid,a2_grid,e_val,ReturnFnParamsCell,1);
            if jj==N_j
                % terminal age has no continuation in TPath
                entireRHS_e=ReturnMatrix_e;
            else
                entireRHS_e=ReturnMatrix_e+DiscountFactorParamsVec*EV; % EV is (a1prime,a2prime), dims 1 and 2
            end

            [Va2,offset1]=max(entireRHS_e,[],1);                              % [1,N_a2,N_a1,N_a2]
            a1primeRefNew_e=reshape(offset1,[N_a2,N_a]);
            aprimeReferencePolicyNew(:,:,e_c,jj)=a1primeRefNew_e;

            [Vtemp,a2primestar]=max(reshape(Va2,[N_a2,N_a]),[],1);           % [1,N_a]
            V(:,e_c,jj)=Vtemp';
            a2primestar=a2primestar';

            a1primestar=reshape(a1primeRefNew_e(a2primestar+N_a2*(0:1:N_a-1)'),[N_a,1]); % [N_a,1]

            Policy(:,e_c,jj)=a1primestar+N_a1*(a2primestar-1);
        end

    end
end

%% Output shape for policy, the same as the folded raw
Policy=shiftdim(Policy,-1);

end
