function [Vtilde,Policy,Valt,Policyalt]=ValueFnIter_FHorz_QuasiHyperbolicExpAssetzSemiExoN_e_raw(n_d1,n_d2,n_d3,n_a1,n_a2,n_z,n_semiz,n_e,N_j, d12_gridvals, d2_gridvals, d3_grid, a1_gridvals, a2_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions, beta0)
% d1 is any other decision, d2 determines experience asset, d3 determines semi-exog state
% a1 is standard endogenous state, a2 is experience asset
% z is exogenous markov state (required), semiz is semi-exog state, e is i.i.d. start-of-period (required)
% aprimeFn = aprimeFn(d2, a2, z, ...)
% Joint exogenous ordering: bothz = [semiz, z], semiz fastest; e is separate

n_bothz=[n_semiz,n_z];

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d12=N_d1*N_d2;
N_d3=prod(n_d3);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a=N_a1*N_a2;
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=N_semiz*N_z;
N_e=prod(n_e);

Valt=zeros(N_a,N_bothz,N_e,N_j,'gpuArray');
Vtilde=zeros(N_a,N_bothz,N_e,N_j,'gpuArray');
Policyalt=zeros(4,N_a,N_bothz,N_e,N_j,'gpuArray');
Policy=zeros(4,N_a,N_bothz,N_e,N_j,'gpuArray');

%%
a2_gridvals=CreateGridvals(n_a2,a2_grid,1);
n_d23=[n_d2,n_d3];

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

n_d=[n_d1,n_d2,n_d3];
N_d=prod(n_d);
d123_gridvals=[repmat(d12_gridvals,N_d3,1),repelem(CreateGridvals(n_d3,d3_grid,1),N_d12,1)];

if vfoptions.lowmemory>0
    special_n_e=ones(1,length(n_e));
end
if vfoptions.lowmemory>1
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
end

% Preallocate
V_ford3_alt=zeros(N_a,N_bothz,N_e,N_d3,'gpuArray');
Policy_ford3_alt=zeros(N_a,N_bothz,N_e,N_d3,'gpuArray');
V_ford3_tilde=zeros(N_a,N_bothz,N_e,N_d3,'gpuArray');
Policy_ford3_tilde=zeros(N_a,N_bothz,N_e,N_d3,'gpuArray');

% Offset for linear indexing into [N_a, N_bothz]
bothz_offset=N_a*reshape(0:N_bothz-1,[1,1,N_bothz]);


%% j=N_j

ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        ReturnMatrix=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,n_a1,n_a1,n_a2,n_bothz,n_e, d123_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,0,0);
        [Vtemp,maxindex]=max(ReturnMatrix,[],1);
        Valt(:,:,:,N_j)=Vtemp;
        d_ind=rem(maxindex-1,N_d)+1;
        d12_ind=rem(d_ind-1,N_d12)+1;
        Policyalt(1,:,:,:,N_j)=rem(d12_ind-1,N_d1)+1; % d1
        Policyalt(2,:,:,:,N_j)=ceil(d12_ind/N_d1); % d2
        Policyalt(3,:,:,:,N_j)=ceil(d_ind/N_d12); % d3
        Policyalt(4,:,:,:,N_j)=ceil(maxindex/N_d); % a1prime
    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            ReturnMatrix_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,n_a1,n_a1,n_a2,n_bothz,special_n_e, d123_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,0,0);
            [Vtemp,maxindex]=max(ReturnMatrix_e,[],1);
            Valt(:,:,e_c,N_j)=Vtemp;
            d_ind=rem(maxindex-1,N_d)+1;
            d12_ind=rem(d_ind-1,N_d12)+1;
            Policyalt(1,:,:,e_c,N_j)=rem(d12_ind-1,N_d1)+1;
            Policyalt(2,:,:,e_c,N_j)=ceil(d12_ind/N_d1);
            Policyalt(3,:,:,e_c,N_j)=ceil(d_ind/N_d12);
            Policyalt(4,:,:,e_c,N_j)=ceil(maxindex/N_d);
        end
    elseif vfoptions.lowmemory==2 % split: vectorize semiz, outer loop z, inner loop e
        for z_c=1:N_z
            semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
            z_valblock=bothz_gridvals_J(semizblock,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,n_a1,n_a1,n_a2,[n_semiz,ones(1,length(n_z))],special_n_e, d123_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, z_valblock, e_val, ReturnFnParamsCell,0,0);
                [Vtemp,maxindex]=max(ReturnMatrix_ze,[],1);
                Valt(:,semizblock,e_c,N_j)=Vtemp;
                d_ind=rem(maxindex-1,N_d)+1;
                d12_ind=rem(d_ind-1,N_d12)+1;
                Policyalt(1,:,semizblock,e_c,N_j)=rem(d12_ind-1,N_d1)+1;
                Policyalt(2,:,semizblock,e_c,N_j)=ceil(d12_ind/N_d1);
                Policyalt(3,:,semizblock,e_c,N_j)=ceil(d_ind/N_d12);
                Policyalt(4,:,semizblock,e_c,N_j)=ceil(maxindex/N_d);
            end
        end
    elseif vfoptions.lowmemory==3 % joint loop over bothz (outer), inner loop e
        for z_c=1:N_bothz
            z_val=bothz_gridvals_J(z_c,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,n_a1,n_a1,n_a2,special_n_bothz,special_n_e, d123_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, z_val, e_val, ReturnFnParamsCell,0,0);
                [Vtemp,maxindex]=max(ReturnMatrix_ze,[],1);
                Valt(:,z_c,e_c,N_j)=Vtemp;
                d_ind=rem(maxindex-1,N_d)+1;
                d12_ind=rem(d_ind-1,N_d12)+1;
                Policyalt(1,:,z_c,e_c,N_j)=rem(d12_ind-1,N_d1)+1;
                Policyalt(2,:,z_c,e_c,N_j)=ceil(d12_ind/N_d1);
                Policyalt(3,:,z_c,e_c,N_j)=ceil(d_ind/N_d12);
                Policyalt(4,:,z_c,e_c,N_j)=ceil(maxindex/N_d);
            end
        end
    end
    % Terminal period: no continuation, so the QH-perceived value equals the exponential one
    Vtilde(:,:,:,N_j)=Valt(:,:,:,N_j);
    Policy(:,:,:,:,N_j)=Policyalt(:,:,:,:,N_j);
else
    % aprime depends on (d2, a1, a2, current_z); independent of d3, semiz, e -- compute once
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,N_j);
    [a2primeIndex,a2primeProbs]=CreateExperienceAssetzFnMatrix(aprimeFn, n_d2, n_a2, n_z, d2_gridvals, a2_grid, z_gridvals_J(:,:,N_j), aprimeFnParamsVec,2);

    aprimeIndex=repelem((1:1:N_a1)',N_d2,N_a2,N_z)+N_a1*repmat(a2primeIndex-1,N_a1,1,1);
    aprimeplus1Index=repelem((1:1:N_a1)',N_d2,N_a2,N_z)+N_a1*repmat(a2primeIndex,N_a1,1,1);
    aprimeProbs_d2a1a2z=repmat(a2primeProbs,N_a1,1,1);
    aprimeIndex_full=repelem(aprimeIndex,1,1,N_semiz); % [N_d2*N_a1, N_a2, N_bothz]
    aprimeplus1Index_full=repelem(aprimeplus1Index,1,1,N_semiz);
    aprimeProbs_full=repelem(aprimeProbs_d2a1a2z,1,1,N_semiz);

    % Integrate over e' first (e is i.i.d. start-of-period); EVpre is [N_a, N_bothz]
    EVpre=sum(reshape(vfoptions.V_Jplus1,[N_a,N_bothz,N_e]).*shiftdim(pi_e_J(:,N_j+1),-2),3);

    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    if vfoptions.lowmemory==0
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));

            ReturnMatrix_d3=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,n_a1,n_a2,n_bothz,n_e, d123_gridvals_val, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,0,0);

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV_2D=reshape(EV,[N_a,N_bothz]);

            lin_lower=aprimeIndex_full+bothz_offset;
            lin_upper=aprimeplus1Index_full+bothz_offset;
            EV1=EV_2D(lin_lower);
            EV2=EV_2D(lin_upper);

            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs_full;
            aprimeProbs_d3(skipinterp)=0;

            entireEV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
            entireEV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            entireEV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);

            % alt (exponential): F + beta*EV
            entireRHS_d3=ReturnMatrix_d3+beta*repelem(entireEV,N_d1,N_a1,1); % broadcasts over e
            [Vtemp,maxindex]=max(entireRHS_d3,[],1);
            V_ford3_alt(:,:,:,d3_c)=shiftdim(Vtemp,1);
            Policy_ford3_alt(:,:,:,d3_c)=shiftdim(maxindex,1);

            % tilde (QH-perceived): F + beta0*beta*EV
            entireRHS_d3=ReturnMatrix_d3+beta0beta*repelem(entireEV,N_d1,N_a1,1); % broadcasts over e
            [Vtemp,maxindex]=max(entireRHS_d3,[],1);
            V_ford3_tilde(:,:,:,d3_c)=shiftdim(Vtemp,1);
            Policy_ford3_tilde(:,:,:,d3_c)=shiftdim(maxindex,1);

        end
    elseif vfoptions.lowmemory==1
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV_2D=reshape(EV,[N_a,N_bothz]);

            lin_lower=aprimeIndex_full+bothz_offset;
            lin_upper=aprimeplus1Index_full+bothz_offset;
            EV1=EV_2D(lin_lower);
            EV2=EV_2D(lin_upper);

            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs_full;
            aprimeProbs_d3(skipinterp)=0;

            entireEV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
            entireEV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            entireEV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            EVbase_qh=repelem(entireEV,N_d1,N_a1,1);
            DiscountedEV_alt=beta*EVbase_qh;
            DiscountedEV_tilde=beta0beta*EVbase_qh;

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_d3e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,n_a1,n_a2,n_bothz,special_n_e, d123_gridvals_val, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,0,0);

                % alt (exponential): F + beta*EV
                entireRHS_d3e=ReturnMatrix_d3e+DiscountedEV_alt;
                [Vtemp,maxindex]=max(entireRHS_d3e,[],1);
                V_ford3_alt(:,:,e_c,d3_c)=shiftdim(Vtemp,1);
                Policy_ford3_alt(:,:,e_c,d3_c)=shiftdim(maxindex,1);

                % tilde (QH-perceived): F + beta0*beta*EV
                entireRHS_d3e=ReturnMatrix_d3e+DiscountedEV_tilde;
                [Vtemp,maxindex]=max(entireRHS_d3e,[],1);
                V_ford3_tilde(:,:,e_c,d3_c)=shiftdim(Vtemp,1);
                Policy_ford3_tilde(:,:,e_c,d3_c)=shiftdim(maxindex,1);

            end
        end
    elseif vfoptions.lowmemory==2 % split: vectorize semiz, outer loop z, inner loop e
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));
            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,N_j);

                EVinf=(EVpre==-Inf);
                EV=EVpre;
                EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                EV=EV*pi_bothz(semizblock,:)';
                EV(EVinf*(pi_bothz(semizblock,:)'>0)>0)=-Inf; % exact -Inf restoration
                EV=reshape(EV,[N_a,1,N_semiz]); % [N_a, 1, N_semiz]
                EV_2D=reshape(EV,[N_a,N_semiz]);

                semizblock_offset=N_a*reshape(0:N_semiz-1,[1,1,N_semiz]);
                EV1=EV_2D(aprimeIndex_full(:,:,semizblock)+semizblock_offset);
                EV2=EV_2D(aprimeplus1Index_full(:,:,semizblock)+semizblock_offset);

                skipinterp=(EV1==EV2);
                aprimeProbs_z=aprimeProbs_full(:,:,semizblock);
                aprimeProbs_z(skipinterp)=0;
                entireEV_z=EV1.*aprimeProbs_z+EV2.*(1-aprimeProbs_z);
                entireEV_z(aprimeProbs_z==0)=EV2(aprimeProbs_z==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                entireEV_z(aprimeProbs_z==1)=EV1(aprimeProbs_z==1);
                EVbase_qh=repelem(entireEV_z,N_d1,N_a1,1);
                DiscountedEV_z_alt=beta*EVbase_qh;
                DiscountedEV_z_tilde=beta0beta*EVbase_qh;

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d3ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,n_a1,n_a2,[n_semiz,ones(1,length(n_z))],special_n_e, d123_gridvals_val, a1_gridvals, a1_gridvals, a2_gridvals, z_valblock, e_val, ReturnFnParamsCell,0,0);
                    % alt (exponential): F + beta*EV
                    entireRHS_d3ze=ReturnMatrix_d3ze+DiscountedEV_z_alt;
                    [Vtemp,maxindex]=max(entireRHS_d3ze,[],1);
                    V_ford3_alt(:,semizblock,e_c,d3_c)=shiftdim(Vtemp,1);
                    Policy_ford3_alt(:,semizblock,e_c,d3_c)=shiftdim(maxindex,1);

                    % tilde (QH-perceived): F + beta0*beta*EV
                    entireRHS_d3ze=ReturnMatrix_d3ze+DiscountedEV_z_tilde;
                    [Vtemp,maxindex]=max(entireRHS_d3ze,[],1);
                    V_ford3_tilde(:,semizblock,e_c,d3_c)=shiftdim(Vtemp,1);
                    Policy_ford3_tilde(:,semizblock,e_c,d3_c)=shiftdim(maxindex,1);

                end
            end
        end
    elseif vfoptions.lowmemory==3 % joint loop over bothz (outer), inner loop e
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);

                EV_z=EVpre.*pi_bothz(z_c,:);
                EV_z(isnan(EV_z))=0;
                EV_z=sum(EV_z,2);

                z_part=ceil(z_c/N_semiz);
                aprime_slice=aprimeIndex(:,:,z_part);
                aprimeplus1_slice=aprimeplus1Index(:,:,z_part);
                aprimeProbs_slice=aprimeProbs_d2a1a2z(:,:,z_part);

                EV1=reshape(EV_z(aprime_slice),[N_d2*N_a1,N_a2]);
                EV2=reshape(EV_z(aprimeplus1_slice),[N_d2*N_a1,N_a2]);

                skipinterp=(EV1==EV2);
                aprimeProbs_z=aprimeProbs_slice;
                aprimeProbs_z(skipinterp)=0;

                entireEV_z=EV1.*aprimeProbs_z+EV2.*(1-aprimeProbs_z);
                entireEV_z(aprimeProbs_z==0)=EV2(aprimeProbs_z==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                entireEV_z(aprimeProbs_z==1)=EV1(aprimeProbs_z==1);
                EVbase_qh=repelem(entireEV_z,N_d1,N_a1);
                DiscountedEV_z_alt=beta*EVbase_qh;
                DiscountedEV_z_tilde=beta0beta*EVbase_qh;

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d3ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,n_a1,n_a2,special_n_bothz,special_n_e, d123_gridvals_val, a1_gridvals, a1_gridvals, a2_gridvals, z_val, e_val, ReturnFnParamsCell,0,0);

                    % alt (exponential): F + beta*EV
                    entireRHS_d3ze=ReturnMatrix_d3ze+DiscountedEV_z_alt;
                    [Vtemp,maxindex]=max(entireRHS_d3ze,[],1);
                    V_ford3_alt(:,z_c,e_c,d3_c)=Vtemp;
                    Policy_ford3_alt(:,z_c,e_c,d3_c)=maxindex;

                    % tilde (QH-perceived): F + beta0*beta*EV
                    entireRHS_d3ze=ReturnMatrix_d3ze+DiscountedEV_z_tilde;
                    [Vtemp,maxindex]=max(entireRHS_d3ze,[],1);
                    V_ford3_tilde(:,z_c,e_c,d3_c)=Vtemp;
                    Policy_ford3_tilde(:,z_c,e_c,d3_c)=maxindex;

                end
            end
        end
    end

    % Max over d3 (now dim 4 of V_ford3_jj/Policy_ford3_jj)
    % Max over d3 (alt, exponential)
    [V_jj,maxindex]=max(V_ford3_alt,[],4);
    Valt(:,:,:,N_j)=V_jj;
    Policyalt(3,:,:,:,N_j)=shiftdim(maxindex,-1); % d3
    maxindex=reshape(maxindex,[N_a*N_bothz*N_e,1]);
    d12a1prime_ind=reshape(Policy_ford3_alt((1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)),[1,N_a,N_bothz,N_e]);
    d12_ind=rem(d12a1prime_ind-1,N_d12)+1;
    Policyalt(1,:,:,:,N_j)=rem(d12_ind-1,N_d1)+1; % d1
    Policyalt(2,:,:,:,N_j)=ceil(d12_ind/N_d1); % d2
    Policyalt(4,:,:,:,N_j)=ceil(d12a1prime_ind/N_d12); % a1prime

    % Max over d3 (tilde, QH-perceived)
    [V_jj,maxindex]=max(V_ford3_tilde,[],4);
    Vtilde(:,:,:,N_j)=V_jj;
    Policy(3,:,:,:,N_j)=shiftdim(maxindex,-1); % d3
    maxindex=reshape(maxindex,[N_a*N_bothz*N_e,1]);
    d12a1prime_ind=reshape(Policy_ford3_tilde((1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)),[1,N_a,N_bothz,N_e]);
    d12_ind=rem(d12a1prime_ind-1,N_d12)+1;
    Policy(1,:,:,:,N_j)=rem(d12_ind-1,N_d1)+1; % d1
    Policy(2,:,:,:,N_j)=ceil(d12_ind/N_d1); % d2
    Policy(4,:,:,:,N_j)=ceil(d12a1prime_ind/N_d12); % a1prime
end

%% Iterate backwards through j
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [a2primeIndex,a2primeProbs]=CreateExperienceAssetzFnMatrix(aprimeFn, n_d2, n_a2, n_z, d2_gridvals, a2_grid, z_gridvals_J(:,:,jj), aprimeFnParamsVec,2);

    aprimeIndex=repelem((1:1:N_a1)',N_d2,N_a2,N_z)+N_a1*repmat(a2primeIndex-1,N_a1,1,1);
    aprimeplus1Index=repelem((1:1:N_a1)',N_d2,N_a2,N_z)+N_a1*repmat(a2primeIndex,N_a1,1,1);
    aprimeProbs_d2a1a2z=repmat(a2primeProbs,N_a1,1,1);
    aprimeIndex_full=repelem(aprimeIndex,1,1,N_semiz);
    aprimeplus1Index_full=repelem(aprimeplus1Index,1,1,N_semiz);
    aprimeProbs_full=repelem(aprimeProbs_d2a1a2z,1,1,N_semiz);

    EVpre=sum(Valt(:,:,:,jj+1).*shiftdim(pi_e_J(:,jj+1),-2),3); % [N_a, N_bothz]

    if vfoptions.lowmemory==0
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));

            ReturnMatrix_d3=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,n_a1,n_a2,n_bothz,n_e, d123_gridvals_val, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,0,0);

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV_2D=reshape(EV,[N_a,N_bothz]);

            lin_lower=aprimeIndex_full+bothz_offset;
            lin_upper=aprimeplus1Index_full+bothz_offset;
            EV1=EV_2D(lin_lower);
            EV2=EV_2D(lin_upper);

            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs_full;
            aprimeProbs_d3(skipinterp)=0;

            entireEV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
            entireEV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            entireEV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);

            % alt (exponential): F + beta*EV
            entireRHS_d3=ReturnMatrix_d3+beta*repelem(entireEV,N_d1,N_a1,1);
            [Vtemp,maxindex]=max(entireRHS_d3,[],1);
            V_ford3_alt(:,:,:,d3_c)=shiftdim(Vtemp,1);
            Policy_ford3_alt(:,:,:,d3_c)=shiftdim(maxindex,1);

            % tilde (QH-perceived): F + beta0*beta*EV
            entireRHS_d3=ReturnMatrix_d3+beta0beta*repelem(entireEV,N_d1,N_a1,1);
            [Vtemp,maxindex]=max(entireRHS_d3,[],1);
            V_ford3_tilde(:,:,:,d3_c)=shiftdim(Vtemp,1);
            Policy_ford3_tilde(:,:,:,d3_c)=shiftdim(maxindex,1);

        end
    elseif vfoptions.lowmemory==1
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV_2D=reshape(EV,[N_a,N_bothz]);

            lin_lower=aprimeIndex_full+bothz_offset;
            lin_upper=aprimeplus1Index_full+bothz_offset;
            EV1=EV_2D(lin_lower);
            EV2=EV_2D(lin_upper);

            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs_full;
            aprimeProbs_d3(skipinterp)=0;

            entireEV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3);
            entireEV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            entireEV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            EVbase_qh=repelem(entireEV,N_d1,N_a1,1);
            DiscountedEV_alt=beta*EVbase_qh;
            DiscountedEV_tilde=beta0beta*EVbase_qh;

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                ReturnMatrix_d3e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,n_a1,n_a2,n_bothz,special_n_e, d123_gridvals_val, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,0,0);

                % alt (exponential): F + beta*EV
                entireRHS_d3e=ReturnMatrix_d3e+DiscountedEV_alt;
                [Vtemp,maxindex]=max(entireRHS_d3e,[],1);
                V_ford3_alt(:,:,e_c,d3_c)=shiftdim(Vtemp,1);
                Policy_ford3_alt(:,:,e_c,d3_c)=shiftdim(maxindex,1);

                % tilde (QH-perceived): F + beta0*beta*EV
                entireRHS_d3e=ReturnMatrix_d3e+DiscountedEV_tilde;
                [Vtemp,maxindex]=max(entireRHS_d3e,[],1);
                V_ford3_tilde(:,:,e_c,d3_c)=shiftdim(Vtemp,1);
                Policy_ford3_tilde(:,:,e_c,d3_c)=shiftdim(maxindex,1);

            end
        end
    elseif vfoptions.lowmemory==2 % split: vectorize semiz, outer loop z, inner loop e
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));
            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,jj);

                EVinf=(EVpre==-Inf);
                EV=EVpre;
                EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                EV=EV*pi_bothz(semizblock,:)';
                EV(EVinf*(pi_bothz(semizblock,:)'>0)>0)=-Inf; % exact -Inf restoration
                EV=reshape(EV,[N_a,1,N_semiz]); % [N_a, 1, N_semiz]
                EV_2D=reshape(EV,[N_a,N_semiz]);

                semizblock_offset=N_a*reshape(0:N_semiz-1,[1,1,N_semiz]);
                EV1=EV_2D(aprimeIndex_full(:,:,semizblock)+semizblock_offset);
                EV2=EV_2D(aprimeplus1Index_full(:,:,semizblock)+semizblock_offset);

                skipinterp=(EV1==EV2);
                aprimeProbs_z=aprimeProbs_full(:,:,semizblock);
                aprimeProbs_z(skipinterp)=0;
                entireEV_z=EV1.*aprimeProbs_z+EV2.*(1-aprimeProbs_z);
                entireEV_z(aprimeProbs_z==0)=EV2(aprimeProbs_z==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                entireEV_z(aprimeProbs_z==1)=EV1(aprimeProbs_z==1);
                EVbase_qh=repelem(entireEV_z,N_d1,N_a1,1);
                DiscountedEV_z_alt=beta*EVbase_qh;
                DiscountedEV_z_tilde=beta0beta*EVbase_qh;

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);
                    ReturnMatrix_d3ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,n_a1,n_a2,[n_semiz,ones(1,length(n_z))],special_n_e, d123_gridvals_val, a1_gridvals, a1_gridvals, a2_gridvals, z_valblock, e_val, ReturnFnParamsCell,0,0);
                    % alt (exponential): F + beta*EV
                    entireRHS_d3ze=ReturnMatrix_d3ze+DiscountedEV_z_alt;
                    [Vtemp,maxindex]=max(entireRHS_d3ze,[],1);
                    V_ford3_alt(:,semizblock,e_c,d3_c)=shiftdim(Vtemp,1);
                    Policy_ford3_alt(:,semizblock,e_c,d3_c)=shiftdim(maxindex,1);

                    % tilde (QH-perceived): F + beta0*beta*EV
                    entireRHS_d3ze=ReturnMatrix_d3ze+DiscountedEV_z_tilde;
                    [Vtemp,maxindex]=max(entireRHS_d3ze,[],1);
                    V_ford3_tilde(:,semizblock,e_c,d3_c)=shiftdim(Vtemp,1);
                    Policy_ford3_tilde(:,semizblock,e_c,d3_c)=shiftdim(maxindex,1);

                end
            end
        end
    elseif vfoptions.lowmemory==3 % joint loop over bothz (outer), inner loop e
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);

                EV_z=EVpre.*pi_bothz(z_c,:);
                EV_z(isnan(EV_z))=0;
                EV_z=sum(EV_z,2);

                z_part=ceil(z_c/N_semiz);
                aprime_slice=aprimeIndex(:,:,z_part);
                aprimeplus1_slice=aprimeplus1Index(:,:,z_part);
                aprimeProbs_slice=aprimeProbs_d2a1a2z(:,:,z_part);

                EV1=reshape(EV_z(aprime_slice),[N_d2*N_a1,N_a2]);
                EV2=reshape(EV_z(aprimeplus1_slice),[N_d2*N_a1,N_a2]);

                skipinterp=(EV1==EV2);
                aprimeProbs_z=aprimeProbs_slice;
                aprimeProbs_z(skipinterp)=0;

                entireEV_z=EV1.*aprimeProbs_z+EV2.*(1-aprimeProbs_z);
                entireEV_z(aprimeProbs_z==0)=EV2(aprimeProbs_z==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                entireEV_z(aprimeProbs_z==1)=EV1(aprimeProbs_z==1);
                EVbase_qh=repelem(entireEV_z,N_d1,N_a1);
                DiscountedEV_z_alt=beta*EVbase_qh;
                DiscountedEV_z_tilde=beta0beta*EVbase_qh;

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);
                    ReturnMatrix_d3ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,n_a1,n_a2,special_n_bothz,special_n_e, d123_gridvals_val, a1_gridvals, a1_gridvals, a2_gridvals, z_val, e_val, ReturnFnParamsCell,0,0);

                    % alt (exponential): F + beta*EV
                    entireRHS_d3ze=ReturnMatrix_d3ze+DiscountedEV_z_alt;
                    [Vtemp,maxindex]=max(entireRHS_d3ze,[],1);
                    V_ford3_alt(:,z_c,e_c,d3_c)=Vtemp;
                    Policy_ford3_alt(:,z_c,e_c,d3_c)=maxindex;

                    % tilde (QH-perceived): F + beta0*beta*EV
                    entireRHS_d3ze=ReturnMatrix_d3ze+DiscountedEV_z_tilde;
                    [Vtemp,maxindex]=max(entireRHS_d3ze,[],1);
                    V_ford3_tilde(:,z_c,e_c,d3_c)=Vtemp;
                    Policy_ford3_tilde(:,z_c,e_c,d3_c)=maxindex;

                end
            end
        end
    end

    % Max over d3 (alt, exponential)
    [V_jj,maxindex]=max(V_ford3_alt,[],4);
    Valt(:,:,:,jj)=V_jj;
    Policyalt(3,:,:,:,jj)=shiftdim(maxindex,-1);
    maxindex=reshape(maxindex,[N_a*N_bothz*N_e,1]);
    d12a1prime_ind=reshape(Policy_ford3_alt((1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)),[1,N_a,N_bothz,N_e]);
    d12_ind=rem(d12a1prime_ind-1,N_d12)+1;
    Policyalt(1,:,:,:,jj)=rem(d12_ind-1,N_d1)+1;
    Policyalt(2,:,:,:,jj)=ceil(d12_ind/N_d1);
    Policyalt(4,:,:,:,jj)=ceil(d12a1prime_ind/N_d12);

    % Max over d3 (tilde, QH-perceived)
    [V_jj,maxindex]=max(V_ford3_tilde,[],4);
    Vtilde(:,:,:,jj)=V_jj;
    Policy(3,:,:,:,jj)=shiftdim(maxindex,-1);
    maxindex=reshape(maxindex,[N_a*N_bothz*N_e,1]);
    d12a1prime_ind=reshape(Policy_ford3_tilde((1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)),[1,N_a,N_bothz,N_e]);
    d12_ind=rem(d12a1prime_ind-1,N_d12)+1;
    Policy(1,:,:,:,jj)=rem(d12_ind-1,N_d1)+1;
    Policy(2,:,:,:,jj)=ceil(d12_ind/N_d1);
    Policy(4,:,:,:,jj)=ceil(d12a1prime_ind/N_d12);
end


end
