function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_LSseed2A_e_raw(V,n_d,n_a,n_z,n_e,N_j, d_gridvals, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% THE SEED SWEEP with TWO endogenous states, finite horizon, slowOLG, with a d and an iid e and without the grid
% interpolation layer. An UNRESTRICTED sweep that also returns the a1prime argmax FOR EACH (d,a2prime),
% [N_d*N_a2,N_a,N_z,N_e,N_j], which is what vfoptions.localsearch needs as its reference. Reached only through
% vfoptions.localsearchseed, which Step1 sets on the standard sweeps of a localsearch solve.
%
% It has to agree with ValueFnIter_FHorz_TPath_SingleStep_e_raw (n_a=[n_a1,n_a2]): same search set, same
% arithmetic, so V is bit-identical. That raw folds (d,a1prime,a2prime) and takes one max; this uses the
% UNFOLDED DC2A_e level 1 return matrix, (d,a1prime,a2prime,a1,a2,z,e), and maxes over a1prime first, then over
% (d,a2prime). TIE-BREAKING IS THE ONE DIFFERENCE.
% j=N_j uses EV=0. R+0 is R exactly, so V still agrees bit for bit with the folded raw.

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(n_e);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% Every lowmemory branch of the e raw is honoured: lowmemory=1 loops over e, lowmemory=2 loops over z and e.
% A seed is a full sweep, and lowmemory is honoured on full sweeps (it is reached with lowmemory>0 by
% transpathoptions.fastOLG=2, whose full sweeps are slowOLG; the restricted sweeps ignore it, the dispatchers
% zero it). Each slice is the lowmemory=0 arithmetic on that slice, with the same DC2A_e level 1 creator, so
% V, Policy and the reference are unchanged.
if vfoptions.lowmemory>0
    special_n_e=ones(1,length(n_e));
end
if vfoptions.lowmemory>1
    special_n_z=ones(1,length(n_z));
end
if vfoptions.lowmemory>=3
    error('vfoptions.lowmemory=K not supported for ValueFnIter_FHorz_TPath_SingleStep_LSseed2A_e_raw')
end

Policy=zeros(N_a,N_z,N_e,N_j,'gpuArray');
aprimeReferencePolicyNew=zeros(N_d*N_a2,N_a,N_z,N_e,N_j,'gpuArray');

Vnext=sum(V.*shiftdim(pi_e_J,-2),3); % Take expectations over e: Vnext(...,jj+1) is read for current age jj, so weight V at age jj+1 by pi_e_J(:,jj+1), the distribution of the e realized in period jj+1; first column is never read

%% Iterate backwards through j, starting from j=N_j
for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);

    if jj<N_j
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        VKronNext_j=Vnext(:,:,1,jj+1);

        EVinf=(VKronNext_j==-Inf);
        EV=VKronNext_j;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_z_J(:,:,jj)';
        EV(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_z]); % [N_a,1,N_z]
        EV=reshape(EV,[N_a1,N_a2,1,1,N_z]);
    end

    if vfoptions.lowmemory==0

        % DC2A_e level 1 keeps d, a1prime and a2prime in separate dimensions, (d,a1prime,a2prime,a1,a2,z,e), which
        % is what the per-(d,a2prime) max below needs
        ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn,n_d,n_z,n_e,d_gridvals,a1_grid,a2_grid,a1_grid,a2_grid,z_gridvals_J(:,:,jj),e_gridvals_J(:,:,jj),ReturnFnParamsCell,1,0);
        if jj==N_j
            % terminal age has no continuation in TPath
            entireRHS=ReturnMatrix;
        else
            entireRHS=ReturnMatrix+DiscountFactorParamsVec*shiftdim(EV,-1); % EV is (a1prime,a2prime,1,1,z), dims 2,3 and 6
        end

        % Two maxima. The first is over a1prime FOR EACH (d,a2prime) and is the whole point of this raw.
        [Vda2,offset1]=max(entireRHS,[],2);                               % [N_d,1,N_a2,N_a1,N_a2,N_z,N_e]
        % No window here, so the argmax is already a grid index in [1,N_a1]
        a1primeRefNew_j=reshape(offset1,[N_d*N_a2,N_a,N_z,N_e]);
        aprimeReferencePolicyNew(:,:,:,:,jj)=a1primeRefNew_j;

        [Vtemp,da2star]=max(reshape(Vda2,[N_d*N_a2,N_a,N_z,N_e]),[],1);  % [1,N_a,N_z,N_e]
        V(:,:,:,jj)=reshape(Vtemp,[N_a,N_z,N_e]);
        da2star=reshape(da2star,[N_a,N_z,N_e]);

        % a1prime at the chosen (d,a2prime). Reshaped because a vector indexed by a vector takes the SOURCE's
        % orientation.
        a1primestar=reshape(a1primeRefNew_j(da2star+N_d*N_a2*(0:1:N_a-1)'+N_d*N_a2*N_a*(0:1:N_z-1)+N_d*N_a2*N_a*N_z*shiftdim(0:1:N_e-1,-1)),[N_a,N_z,N_e]); % [N_a,N_z,N_e]
        dstar=rem(da2star-1,N_d)+1;
        a2primestar=ceil(da2star/N_d);

        % The folded (d,aprime) index, d fastest, aprime=(a1prime,a2prime) with a1prime fastest, as the folded raw
        Policy(:,:,:,jj)=dstar+N_d*(a1primestar-1)+N_d*N_a1*(a2primestar-1);

    elseif vfoptions.lowmemory==1

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            % The same DC2A_e level 1 creator on this e: (d,a1prime,a2prime,a1,a2,z)
            ReturnMatrix_e=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn,n_d,n_z,special_n_e,d_gridvals,a1_grid,a2_grid,a1_grid,a2_grid,z_gridvals_J(:,:,jj),e_val,ReturnFnParamsCell,1,0);
            if jj==N_j
                % terminal age has no continuation in TPath
                entireRHS_e=ReturnMatrix_e;
            else
                entireRHS_e=ReturnMatrix_e+DiscountFactorParamsVec*shiftdim(EV,-1); % EV is (a1prime,a2prime,1,1,z), dims 2,3 and 6
            end

            [Vda2,offset1]=max(entireRHS_e,[],2);                         % [N_d,1,N_a2,N_a1,N_a2,N_z]
            a1primeRefNew_e=reshape(offset1,[N_d*N_a2,N_a,N_z]);
            aprimeReferencePolicyNew(:,:,:,e_c,jj)=a1primeRefNew_e;

            [Vtemp,da2star]=max(reshape(Vda2,[N_d*N_a2,N_a,N_z]),[],1);  % [1,N_a,N_z]
            V(:,:,e_c,jj)=reshape(Vtemp,[N_a,N_z]);
            da2star=reshape(da2star,[N_a,N_z]);

            a1primestar=reshape(a1primeRefNew_e(da2star+N_d*N_a2*(0:1:N_a-1)'+N_d*N_a2*N_a*(0:1:N_z-1)),[N_a,N_z]); % [N_a,N_z]
            dstar=rem(da2star-1,N_d)+1;
            a2primestar=ceil(da2star/N_d);

            Policy(:,:,e_c,jj)=dstar+N_d*(a1primestar-1)+N_d*N_a1*(a2primestar-1);
        end

    elseif vfoptions.lowmemory==2

        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,jj);
            if jj<N_j
                EV_z=EV(:,:,1,1,z_c); % (a1prime,a2prime)
            end

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                % The same DC2A_e level 1 creator on this (z,e): (d,a1prime,a2prime,a1,a2)
                ReturnMatrix_ze=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn,n_d,special_n_z,special_n_e,d_gridvals,a1_grid,a2_grid,a1_grid,a2_grid,z_val,e_val,ReturnFnParamsCell,1,0);
                if jj==N_j
                    % terminal age has no continuation in TPath
                    entireRHS_ze=ReturnMatrix_ze;
                else
                    entireRHS_ze=ReturnMatrix_ze+DiscountFactorParamsVec*shiftdim(EV_z,-1); % EV_z is (a1prime,a2prime), dims 2 and 3
                end

                [Vda2,offset1]=max(entireRHS_ze,[],2);                    % [N_d,1,N_a2,N_a1,N_a2]
                a1primeRefNew_ze=reshape(offset1,[N_d*N_a2,N_a]);
                aprimeReferencePolicyNew(:,:,z_c,e_c,jj)=a1primeRefNew_ze;

                [Vtemp,da2star]=max(reshape(Vda2,[N_d*N_a2,N_a]),[],1);  % [1,N_a]
                V(:,z_c,e_c,jj)=Vtemp';
                da2star=da2star';

                a1primestar=reshape(a1primeRefNew_ze(da2star+N_d*N_a2*(0:1:N_a-1)'),[N_a,1]); % [N_a,1]
                dstar=rem(da2star-1,N_d)+1;
                a2primestar=ceil(da2star/N_d);

                Policy(:,z_c,e_c,jj)=dstar+N_d*(a1primestar-1)+N_d*N_a1*(a2primestar-1);
            end
        end

    end
end

%% Output shape for policy, the same as the folded raw
Policy=shiftdim(Policy,-1);

end
