function [Vtilde,Policy,Valt,Policyalt]=ValueFnIter_FHorz_QuasiHyperbolicExpAssetzSemiExoN_GI2A_e_raw(n_d1, n_d2, n_d3, n_a1, n_a2, n_a3, n_z, n_semiz, n_e, N_j, d12_gridvals, d2_gridvals, d3_grid, a1_grid, a2_gridvals, a3_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions, beta0)
% SemiExo graft of ValueFnIter_FHorz_ExpAssetz_GI2A_e_raw (which supplies the GI2A grid-interp math).
% d1 is any other decision, d2 determines experience asset (a3), d3 determines semi-exog state (semiz).
% a1 is the grid-interpolated standard asset; a2 is a folded standard asset (choice a2prime); a3 is the experience asset.
% z is exogenous Markov, semiz is semi-exogenous; bothz=(semiz,z) with semiz varying fastest.
% aprimeFn = aprimeFn(d2, a3, z, ...)   (depends on the current Markov z only, never semiz nor e)
% Policy stores (d12, d3, a1prime-midpoint, a2prime, a1prime-L2index) plus the appended L2flag row (d12 is the joint (d1,d2) index).
% lowmemory: 3 shocks {z,semiz,e} => levels {0,1,2,3}.
%   =0 vectorise bothz and e; =1 loop e (bothz parallel); =2 outer-loop z / inner-loop e (semiz parallel); =3 joint bothz outer / inner-loop e.
% EV convention follows this family's SemiExo GI1 raws: expectation over bothzprime first, then the
% 2-corner interp onto a3prime (aprimeFn sees the current z only, so the aprime indices are d3-independent).
% As aprimeFn does not depend on e, DiscountedEV has no e dimension and broadcasts over e.

n_bothz=[n_semiz,n_z]; % These are the return function arguments

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d12=N_d1*N_d2;
N_d3=prod(n_d3);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a3=prod(n_a3);
N_a=N_a1*N_a2*N_a3;
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);
N_e=prod(n_e);

Valt=zeros(N_a,N_bothz,N_e,N_j,'gpuArray');
Vtilde=zeros(N_a,N_bothz,N_e,N_j,'gpuArray');
Policyalt=zeros(6,N_a,N_bothz,N_e,N_j,'gpuArray');
Policyalt(6,:,:,:,:)=2;
Policy=zeros(6,N_a,N_bothz,N_e,N_j,'gpuArray'); % (d12, d3, a1prime-midpoint, a2prime, a1primeL2ind)
Policy(6,:,:,:,:)=2; % 1=all weight to lower coarse a1, 2=usual linear weights, 3=all weight to upper coarse a1

%%
bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

d2ind_vec=repelem((1:1:N_d2)',N_d1,1); % [N_d12,1]; maps d12-index to d2-component

if vfoptions.lowmemory>0
    special_n_e=ones(1,length(n_e));
end
if vfoptions.lowmemory==2
    special_n_semiz=[n_semiz,ones(1,length(n_z))]; % semiz vectorised, z scalar (lowmemory=2 split over z)
elseif vfoptions.lowmemory==3
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
end

% Preallocate (for the d3-loop sections, which loop over d3 and then max over d3)
V_ford3_alt=zeros(N_a,N_bothz,N_e,N_d3,'gpuArray');
V_ford3_tilde=zeros(N_a,N_bothz,N_e,N_d3,'gpuArray');
Policy4_ford3_alt=zeros(4,N_a,N_bothz,N_e,N_d3,'gpuArray');
Policy4_ford3_tilde=zeros(4,N_a,N_bothz,N_e,N_d3,'gpuArray'); % (d12, a1prime-midpoint, a2prime, a1primeL2ind)
flag_ford3_alt=2*ones(N_a,N_bothz,N_e,N_d3,'gpuArray');
flag_ford3_tilde=2*ones(N_a,N_bothz,N_e,N_d3,'gpuArray');

% Grid interpolation
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
a1prime_grid=interp1(1:1:N_a1,a1_grid,linspace(1,N_a1,N_a1+(N_a1-1)*n2short))';
N_a1fine=length(a1prime_grid);

aind=gpuArray(0:1:N_a-1);
bothzBind=shiftdim(gpuArray(0:1:N_bothz-1),-1);
eBind=shiftdim(gpuArray(0:1:N_e-1),-2);
semizBind=shiftdim(gpuArray(0:1:N_semiz-1),-1);

bothz_offset=N_a*reshape(0:N_bothz-1,[1,1,N_bothz]);

%% j=N_j
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];

            ReturnMatrix_d3=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 1);
            [~,maxindex]=max(ReturnMatrix_d3,[],2);
            midpoint_alt=max(min(maxindex,N_a1-1),2);

            a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii_d3=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 2);
            [Vtempii,maxindexL2]=max(ReturnMatrix_ii_d3,[],1);
            V_ford3_alt(:,:,:,d3_c)=shiftdim(Vtempii,1);

            d_ind        =rem(maxindexL2-1,N_d12)+1;
            maxindexL2a1 =rem(floor((maxindexL2-1)/N_d12),n2long)+1;
            maxindexL2a2 =floor((maxindexL2-1)/(N_d12*n2long))+1;

            allind=d_ind + N_d12*(maxindexL2a2-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*bothzBind + N_d12*N_a2*N_a*N_bothz*eBind;
            Policy4_ford3_alt(1,:,:,:,d3_c)=d_ind;
            Policy4_ford3_alt(2,:,:,:,d3_c)=midpoint_alt(allind);
            Policy4_ford3_alt(3,:,:,:,d3_c)=maxindexL2a2;
            Policy4_ford3_alt(4,:,:,:,d3_c)=maxindexL2a1;

            linidx_lower=d_ind                   + N_d12*n2long*(maxindexL2a2-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind + N_d12*n2long*N_a2*N_a*N_bothz*eBind;
            linidx_upper=d_ind + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind + N_d12*n2long*N_a2*N_a*N_bothz*eBind;
            isInfLower   =(ReturnMatrix_ii_d3(linidx_lower)==-Inf);
            isInfUpper   =(ReturnMatrix_ii_d3(linidx_upper)==-Inf);
            inLowerStrict=(maxindexL2a1>=2)         & (maxindexL2a1<=n2short+1);
            inUpperStrict=(maxindexL2a1>=n2short+3) & (maxindexL2a1<=n2long-1);
            flag_ford3_alt(:,:,:,d3_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),1);
        end

    elseif vfoptions.lowmemory==1
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_d3e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, special_n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 1);
                [~,maxindex]=max(ReturnMatrix_d3e,[],2);
                midpoint_alt=max(min(maxindex,N_a1-1),2);

                a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii_d3e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 2);
                [Vtempii,maxindexL2]=max(ReturnMatrix_ii_d3e,[],1);
                V_ford3_alt(:,:,e_c,d3_c)=shiftdim(Vtempii,1);

                d_ind        =rem(maxindexL2-1,N_d12)+1;
                maxindexL2a1 =rem(floor((maxindexL2-1)/N_d12),n2long)+1;
                maxindexL2a2 =floor((maxindexL2-1)/(N_d12*n2long))+1;

                allind=d_ind + N_d12*(maxindexL2a2-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*bothzBind;
                Policy4_ford3_alt(1,:,:,e_c,d3_c)=d_ind;
                Policy4_ford3_alt(2,:,:,e_c,d3_c)=midpoint_alt(allind);
                Policy4_ford3_alt(3,:,:,e_c,d3_c)=maxindexL2a2;
                Policy4_ford3_alt(4,:,:,e_c,d3_c)=maxindexL2a1;

                linidx_lower=d_ind                   + N_d12*n2long*(maxindexL2a2-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind;
                linidx_upper=d_ind + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind;
                isInfLower   =(ReturnMatrix_ii_d3e(linidx_lower)==-Inf);
                isInfUpper   =(ReturnMatrix_ii_d3e(linidx_upper)==-Inf);
                inLowerStrict=(maxindexL2a1>=2)         & (maxindexL2a1<=n2short+1);
                inUpperStrict=(maxindexL2a1>=n2short+3) & (maxindexL2a1<=n2long-1);
                flag_ford3_alt(:,:,e_c,d3_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),1);
            end
        end

    elseif vfoptions.lowmemory==2 % outer z (markov), inner e, vectorize semiz
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,N_j);
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d3e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_semiz, special_n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell, 1);
                    [~,maxindex]=max(ReturnMatrix_d3e,[],2);
                    midpoint_alt=max(min(maxindex,N_a1-1),2);

                    a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii_d3e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_semiz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell, 2);
                    [Vtempii,maxindexL2]=max(ReturnMatrix_ii_d3e,[],1);
                    V_ford3_alt(:,semizblock,e_c,d3_c)=shiftdim(Vtempii,1);

                    d_ind        =rem(maxindexL2-1,N_d12)+1;
                    maxindexL2a1 =rem(floor((maxindexL2-1)/N_d12),n2long)+1;
                    maxindexL2a2 =floor((maxindexL2-1)/(N_d12*n2long))+1;

                    allind=d_ind + N_d12*(maxindexL2a2-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*semizBind;
                    Policy4_ford3_alt(1,:,semizblock,e_c,d3_c)=d_ind;
                    Policy4_ford3_alt(2,:,semizblock,e_c,d3_c)=midpoint_alt(allind);
                    Policy4_ford3_alt(3,:,semizblock,e_c,d3_c)=maxindexL2a2;
                    Policy4_ford3_alt(4,:,semizblock,e_c,d3_c)=maxindexL2a1;

                    linidx_lower=d_ind                   + N_d12*n2long*(maxindexL2a2-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*semizBind;
                    linidx_upper=d_ind + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*semizBind;
                    isInfLower   =(ReturnMatrix_ii_d3e(linidx_lower)==-Inf);
                    isInfUpper   =(ReturnMatrix_ii_d3e(linidx_upper)==-Inf);
                    inLowerStrict=(maxindexL2a1>=2)         & (maxindexL2a1<=n2short+1);
                    inUpperStrict=(maxindexL2a1>=n2short+3) & (maxindexL2a1<=n2long-1);
                    flag_ford3_alt(:,semizblock,e_c,d3_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),1);
                end
            end
        end

    elseif vfoptions.lowmemory==3 % joint bothz, inner e
        for d3_c=1:N_d3
            d123_gridvals_val=[d12_gridvals,repelem(d3_grid(d3_c),N_d12,1)];

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d3ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_bothz, special_n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 1);
                    [~,maxindex]=max(ReturnMatrix_d3ze,[],2);
                    midpoint_alt=max(min(maxindex,N_a1-1),2);

                    a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii_d3ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_bothz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 2);
                    [Vtempii,maxindexL2]=max(ReturnMatrix_ii_d3ze,[],1);
                    V_ford3_alt(:,z_c,e_c,d3_c)=shiftdim(Vtempii,1);

                    d_ind        =rem(maxindexL2-1,N_d12)+1;
                    maxindexL2a1 =rem(floor((maxindexL2-1)/N_d12),n2long)+1;
                    maxindexL2a2 =floor((maxindexL2-1)/(N_d12*n2long))+1;

                    allind=d_ind + N_d12*(maxindexL2a2-1) + N_d12*N_a2*aind;
                    Policy4_ford3_alt(1,:,z_c,e_c,d3_c)=d_ind;
                    Policy4_ford3_alt(2,:,z_c,e_c,d3_c)=midpoint_alt(allind);
                    Policy4_ford3_alt(3,:,z_c,e_c,d3_c)=maxindexL2a2;
                    Policy4_ford3_alt(4,:,z_c,e_c,d3_c)=maxindexL2a1;

                    linidx_lower=d_ind                   + N_d12*n2long*(maxindexL2a2-1) + N_d12*n2long*N_a2*aind;
                    linidx_upper=d_ind + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2-1) + N_d12*n2long*N_a2*aind;
                    isInfLower   =(ReturnMatrix_ii_d3ze(linidx_lower)==-Inf);
                    isInfUpper   =(ReturnMatrix_ii_d3ze(linidx_upper)==-Inf);
                    inLowerStrict=(maxindexL2a1>=2)         & (maxindexL2a1<=n2short+1);
                    inUpperStrict=(maxindexL2a1>=n2short+3) & (maxindexL2a1<=n2long-1);
                    flag_ford3_alt(:,z_c,e_c,d3_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),1);
                end
            end
        end
    end
    % Max over d3 and unpack
    [V_jj,maxindex]=max(V_ford3_alt,[],4);
    Valt(:,:,:,N_j)=V_jj;
    Policyalt(2,:,:,:,N_j)=shiftdim(maxindex,-1); % d3
    maxindex=reshape(maxindex,[N_a*N_bothz*N_e,1]);
    temp=4*((1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)-1);
    Policyalt(1,:,:,:,N_j)=reshape(Policy4_ford3_alt(1+temp),[1,N_a,N_bothz,N_e]); % d12
    Policyalt(3,:,:,:,N_j)=reshape(Policy4_ford3_alt(2+temp),[1,N_a,N_bothz,N_e]); % a1prime midpoint_alt
    Policyalt(4,:,:,:,N_j)=reshape(Policy4_ford3_alt(3+temp),[1,N_a,N_bothz,N_e]); % a2prime
    Policyalt(5,:,:,:,N_j)=reshape(Policy4_ford3_alt(4+temp),[1,N_a,N_bothz,N_e]); % a1primeL2ind
    Policyalt(6,:,:,:,N_j)=reshape(flag_ford3_alt((1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)),[1,N_a,N_bothz,N_e]);

    % Terminal period: no continuation, so the QH-perceived objects equal the exponential ones
    Vtilde(:,:,:,N_j)=Valt(:,:,:,N_j);
    Policy(:,:,:,:,N_j)=Policyalt(:,:,:,:,N_j);
    Policy(6,:,:,:,N_j)=Policyalt(6,:,:,:,N_j);
else
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    EVpre=squeeze(sum(reshape(vfoptions.V_Jplus1,[N_a,N_bothz,N_e]).*shiftdim(pi_e_J(:,N_j+1),-2),3)); % [N_a,N_bothz]

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,N_j);
    [a3primeIndex,a3primeProbs]=CreateExperienceAssetzFnMatrix(aprimeFn, n_d2, n_a3, n_z, d2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), aprimeFnParamsVec,2);
    % a3primeIndex/a3primeProbs are [N_d2,N_a3,N_z] (lower grid point index and its weight)

    a1_col=repmat(repelem((1:N_a1)',N_d2,1),N_a2,1);
    a2_col=repelem((0:N_a2-1)',N_d2*N_a1,1);
    a3pIdx_repd=repmat(a3primeIndex,N_a1*N_a2,1,1);
    aprimeIndex     =a1_col + N_a1*a2_col + N_a1*N_a2*(a3pIdx_repd-1); % [N_d2*N_a1*N_a2,N_a3,N_z]
    aprimeplus1Index=a1_col + N_a1*a2_col + N_a1*N_a2*a3pIdx_repd;
    aprimeProbs=repmat(a3primeProbs,N_a1*N_a2,1,1);
    % expand the current z dependence to bothz (semiz fastest)
    aprimeIndex_full=repelem(aprimeIndex,1,1,N_semiz); % [N_d2*N_a1*N_a2,N_a3,N_bothz]
    aprimeplus1Index_full=repelem(aprimeplus1Index,1,1,N_semiz);
    aprimeProbs_full=repelem(aprimeProbs,1,1,N_semiz);

    if vfoptions.lowmemory==0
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
            aprimeProbs_d3=aprimeProbs_full; % copy, as the skipinterp zeros differ by d3
            aprimeProbs_d3(skipinterp)=0;

            entireEV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % [N_d2*N_a1*N_a2,N_a3,N_bothz]
            entireEV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            entireEV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);

            EVbase_qh=reshape(entireEV,[N_d2,N_a1,N_a2,1,1,N_a3,N_bothz]);
            DiscountedEV_alt=beta*EVbase_qh;
            DiscountedEVinterp_alt=permute(interp1(a1_grid,permute(DiscountedEV_alt,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

            DiscountedEV_tilde=beta0beta*EVbase_qh;
            DiscountedEVinterp_tilde=permute(interp1(a1_grid,permute(DiscountedEV_tilde,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

            ReturnMatrix_d3=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 1);

            % --- alt pass ---
            entireRHS_d3_alt=ReturnMatrix_d3+repelem(DiscountedEV_alt,N_d1,1,1,1,1,1,1); % broadcasts over e
            [~,maxindex_alt]=max(entireRHS_d3_alt,[],2);
            midpoint_alt=max(min(maxindex_alt,N_a1-1),2);

            a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii_d3_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 3);
            aprimez=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_bothz-1),-5);
            entireRHS_ii_d3_alt=reshape(ReturnMatrix_ii_d3_alt+DiscountedEVinterp_alt(aprimez),[N_d12*n2long*N_a2,N_a,N_bothz,N_e]); % broadcasts over e
            [Vtempii_alt,maxindexL2_alt]=max(entireRHS_ii_d3_alt,[],1);
            V_ford3_alt(:,:,:,d3_c)=shiftdim(Vtempii_alt,1);

            d_ind_alt        =rem(maxindexL2_alt-1,N_d12)+1;
            maxindexL2a1_alt =rem(floor((maxindexL2_alt-1)/N_d12),n2long)+1;
            maxindexL2a2_alt =floor((maxindexL2_alt-1)/(N_d12*n2long))+1;

            allind_alt=d_ind_alt + N_d12*(maxindexL2a2_alt-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*bothzBind + N_d12*N_a2*N_a*N_bothz*eBind;
            Policy4_ford3_alt(1,:,:,:,d3_c)=d_ind_alt;
            Policy4_ford3_alt(2,:,:,:,d3_c)=midpoint_alt(allind_alt);
            Policy4_ford3_alt(3,:,:,:,d3_c)=maxindexL2a2_alt;
            Policy4_ford3_alt(4,:,:,:,d3_c)=maxindexL2a1_alt;

            linidx_lower_alt=d_ind_alt                   + N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind + N_d12*n2long*N_a2*N_a*N_bothz*eBind;
            linidx_upper_alt=d_ind_alt + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind + N_d12*n2long*N_a2*N_a*N_bothz*eBind;
            isInfLower_alt   =(ReturnMatrix_ii_d3_alt(linidx_lower_alt)==-Inf);
            isInfUpper_alt   =(ReturnMatrix_ii_d3_alt(linidx_upper_alt)==-Inf);
            inLowerStrict_alt=(maxindexL2a1_alt>=2)         & (maxindexL2a1_alt<=n2short+1);
            inUpperStrict_alt=(maxindexL2a1_alt>=n2short+3) & (maxindexL2a1_alt<=n2long-1);
            flag_ford3_alt(:,:,:,d3_c)=shiftdim(2 + (inLowerStrict_alt & isInfLower_alt) - (inUpperStrict_alt & isInfUpper_alt),1);

            % --- tilde pass ---
            entireRHS_d3_tilde=ReturnMatrix_d3+repelem(DiscountedEV_tilde,N_d1,1,1,1,1,1,1); % broadcasts over e
            [~,maxindex_tilde]=max(entireRHS_d3_tilde,[],2);
            midpoint_tilde=max(min(maxindex_tilde,N_a1-1),2);

            a1primeindexes=(midpoint_tilde+(midpoint_tilde-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii_d3_tilde=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 3);
            aprimez=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_bothz-1),-5);
            entireRHS_ii_d3_tilde=reshape(ReturnMatrix_ii_d3_tilde+DiscountedEVinterp_tilde(aprimez),[N_d12*n2long*N_a2,N_a,N_bothz,N_e]); % broadcasts over e
            [Vtempii_tilde,maxindexL2_tilde]=max(entireRHS_ii_d3_tilde,[],1);
            V_ford3_tilde(:,:,:,d3_c)=shiftdim(Vtempii_tilde,1);

            d_ind_tilde        =rem(maxindexL2_tilde-1,N_d12)+1;
            maxindexL2a1_tilde =rem(floor((maxindexL2_tilde-1)/N_d12),n2long)+1;
            maxindexL2a2_tilde =floor((maxindexL2_tilde-1)/(N_d12*n2long))+1;

            allind_tilde=d_ind_tilde + N_d12*(maxindexL2a2_tilde-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*bothzBind + N_d12*N_a2*N_a*N_bothz*eBind;
            Policy4_ford3_tilde(1,:,:,:,d3_c)=d_ind_tilde;
            Policy4_ford3_tilde(2,:,:,:,d3_c)=midpoint_tilde(allind_tilde);
            Policy4_ford3_tilde(3,:,:,:,d3_c)=maxindexL2a2_tilde;
            Policy4_ford3_tilde(4,:,:,:,d3_c)=maxindexL2a1_tilde;

            linidx_lower_tilde=d_ind_tilde                   + N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind + N_d12*n2long*N_a2*N_a*N_bothz*eBind;
            linidx_upper_tilde=d_ind_tilde + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind + N_d12*n2long*N_a2*N_a*N_bothz*eBind;
            isInfLower_tilde   =(ReturnMatrix_ii_d3_tilde(linidx_lower_tilde)==-Inf);
            isInfUpper_tilde   =(ReturnMatrix_ii_d3_tilde(linidx_upper_tilde)==-Inf);
            inLowerStrict_tilde=(maxindexL2a1_tilde>=2)         & (maxindexL2a1_tilde<=n2short+1);
            inUpperStrict_tilde=(maxindexL2a1_tilde>=n2short+3) & (maxindexL2a1_tilde<=n2long-1);
            flag_ford3_tilde(:,:,:,d3_c)=shiftdim(2 + (inLowerStrict_tilde & isInfLower_tilde) - (inUpperStrict_tilde & isInfUpper_tilde),1);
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
            aprimeProbs_d3=aprimeProbs_full; % copy, as the skipinterp zeros differ by d3
            aprimeProbs_d3(skipinterp)=0;

            entireEV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % [N_d2*N_a1*N_a2,N_a3,N_bothz]
            entireEV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            entireEV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);

            EVbase_qh=reshape(entireEV,[N_d2,N_a1,N_a2,1,1,N_a3,N_bothz]);
            DiscountedEV_alt=beta*EVbase_qh;
            DiscountedEVinterp_alt=permute(interp1(a1_grid,permute(DiscountedEV_alt,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

            DiscountedEV_tilde=beta0beta*EVbase_qh;
            DiscountedEVinterp_tilde=permute(interp1(a1_grid,permute(DiscountedEV_tilde,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                ReturnMatrix_d3e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, special_n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 1);

            % --- alt pass ---
                entireRHS_d3e_alt=ReturnMatrix_d3e+repelem(DiscountedEV_alt,N_d1,1,1,1,1,1,1);
                [~,maxindex_alt]=max(entireRHS_d3e_alt,[],2);
                midpoint_alt=max(min(maxindex_alt,N_a1-1),2);

                a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii_d3e_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 3);
                aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_bothz-1),-5);
                entireRHS_ii_d3e_alt=reshape(ReturnMatrix_ii_d3e_alt+DiscountedEVinterp_alt(aprime),[N_d12*n2long*N_a2,N_a,N_bothz]);
                [Vtempii_alt,maxindexL2_alt]=max(entireRHS_ii_d3e_alt,[],1);
                V_ford3_alt(:,:,e_c,d3_c)=shiftdim(Vtempii_alt,1);

                d_ind_alt        =rem(maxindexL2_alt-1,N_d12)+1;
                maxindexL2a1_alt =rem(floor((maxindexL2_alt-1)/N_d12),n2long)+1;
                maxindexL2a2_alt =floor((maxindexL2_alt-1)/(N_d12*n2long))+1;

                allind_alt=d_ind_alt + N_d12*(maxindexL2a2_alt-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*bothzBind;
                Policy4_ford3_alt(1,:,:,e_c,d3_c)=d_ind_alt;
                Policy4_ford3_alt(2,:,:,e_c,d3_c)=midpoint_alt(allind_alt);
                Policy4_ford3_alt(3,:,:,e_c,d3_c)=maxindexL2a2_alt;
                Policy4_ford3_alt(4,:,:,e_c,d3_c)=maxindexL2a1_alt;

                linidx_lower_alt=d_ind_alt                   + N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind;
                linidx_upper_alt=d_ind_alt + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind;
                isInfLower_alt   =(ReturnMatrix_ii_d3e_alt(linidx_lower_alt)==-Inf);
                isInfUpper_alt   =(ReturnMatrix_ii_d3e_alt(linidx_upper_alt)==-Inf);
                inLowerStrict_alt=(maxindexL2a1_alt>=2)         & (maxindexL2a1_alt<=n2short+1);
                inUpperStrict_alt=(maxindexL2a1_alt>=n2short+3) & (maxindexL2a1_alt<=n2long-1);
                flag_ford3_alt(:,:,e_c,d3_c)=shiftdim(2 + (inLowerStrict_alt & isInfLower_alt) - (inUpperStrict_alt & isInfUpper_alt),1);

            % --- tilde pass ---
                entireRHS_d3e_tilde=ReturnMatrix_d3e+repelem(DiscountedEV_tilde,N_d1,1,1,1,1,1,1);
                [~,maxindex_tilde]=max(entireRHS_d3e_tilde,[],2);
                midpoint_tilde=max(min(maxindex_tilde,N_a1-1),2);

                a1primeindexes=(midpoint_tilde+(midpoint_tilde-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii_d3e_tilde=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 3);
                aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_bothz-1),-5);
                entireRHS_ii_d3e_tilde=reshape(ReturnMatrix_ii_d3e_tilde+DiscountedEVinterp_tilde(aprime),[N_d12*n2long*N_a2,N_a,N_bothz]);
                [Vtempii_tilde,maxindexL2_tilde]=max(entireRHS_ii_d3e_tilde,[],1);
                V_ford3_tilde(:,:,e_c,d3_c)=shiftdim(Vtempii_tilde,1);

                d_ind_tilde        =rem(maxindexL2_tilde-1,N_d12)+1;
                maxindexL2a1_tilde =rem(floor((maxindexL2_tilde-1)/N_d12),n2long)+1;
                maxindexL2a2_tilde =floor((maxindexL2_tilde-1)/(N_d12*n2long))+1;

                allind_tilde=d_ind_tilde + N_d12*(maxindexL2a2_tilde-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*bothzBind;
                Policy4_ford3_tilde(1,:,:,e_c,d3_c)=d_ind_tilde;
                Policy4_ford3_tilde(2,:,:,e_c,d3_c)=midpoint_tilde(allind_tilde);
                Policy4_ford3_tilde(3,:,:,e_c,d3_c)=maxindexL2a2_tilde;
                Policy4_ford3_tilde(4,:,:,e_c,d3_c)=maxindexL2a1_tilde;

                linidx_lower_tilde=d_ind_tilde                   + N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind;
                linidx_upper_tilde=d_ind_tilde + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind;
                isInfLower_tilde   =(ReturnMatrix_ii_d3e_tilde(linidx_lower_tilde)==-Inf);
                isInfUpper_tilde   =(ReturnMatrix_ii_d3e_tilde(linidx_upper_tilde)==-Inf);
                inLowerStrict_tilde=(maxindexL2a1_tilde>=2)         & (maxindexL2a1_tilde<=n2short+1);
                inUpperStrict_tilde=(maxindexL2a1_tilde>=n2short+3) & (maxindexL2a1_tilde<=n2long-1);
                flag_ford3_tilde(:,:,e_c,d3_c)=shiftdim(2 + (inLowerStrict_tilde & isInfLower_tilde) - (inUpperStrict_tilde & isInfUpper_tilde),1);
            end
        end

    elseif vfoptions.lowmemory==2 % outer z (markov), inner e, vectorize semiz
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
                EV=reshape(EV,[N_a,1,N_semiz]);
                EV_2D=reshape(EV,[N_a,N_semiz]);

                semizblock_offset=N_a*reshape(0:N_semiz-1,[1,1,N_semiz]);
                EV1=EV_2D(aprimeIndex_full(:,:,semizblock)+semizblock_offset);
                EV2=EV_2D(aprimeplus1Index_full(:,:,semizblock)+semizblock_offset);

                skipinterp=(EV1==EV2);
                aprimeProbs_z=aprimeProbs_full(:,:,semizblock); % copy, as the skipinterp zeros differ by (d3,z)
                aprimeProbs_z(skipinterp)=0;

                entireEV_z=EV1.*aprimeProbs_z+EV2.*(1-aprimeProbs_z); % [N_d2*N_a1*N_a2,N_a3,N_semiz]
                entireEV_z(aprimeProbs_z==0)=EV2(aprimeProbs_z==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                entireEV_z(aprimeProbs_z==1)=EV1(aprimeProbs_z==1);

                EVbase_qh=reshape(entireEV_z,[N_d2,N_a1,N_a2,1,1,N_a3,N_semiz]);
                DiscountedEV_alt=beta*EVbase_qh;
                DiscountedEVinterp_alt=permute(interp1(a1_grid,permute(DiscountedEV_alt,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

                DiscountedEV_tilde=beta0beta*EVbase_qh;
                DiscountedEVinterp_tilde=permute(interp1(a1_grid,permute(DiscountedEV_tilde,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);

                    ReturnMatrix_d3e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_semiz, special_n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell, 1);

                % --- alt pass ---
                    entireRHS_d3e_alt=ReturnMatrix_d3e+repelem(DiscountedEV_alt,N_d1,1,1,1,1,1,1);
                    [~,maxindex_alt]=max(entireRHS_d3e_alt,[],2);
                    midpoint_alt=max(min(maxindex_alt,N_a1-1),2);

                    a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii_d3e_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_semiz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell, 3);
                    aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_semiz-1),-5);
                    entireRHS_ii_d3e_alt=reshape(ReturnMatrix_ii_d3e_alt+DiscountedEVinterp_alt(aprime),[N_d12*n2long*N_a2,N_a,N_semiz]);
                    [Vtempii_alt,maxindexL2_alt]=max(entireRHS_ii_d3e_alt,[],1);
                    V_ford3_alt(:,semizblock,e_c,d3_c)=shiftdim(Vtempii_alt,1);

                    d_ind_alt        =rem(maxindexL2_alt-1,N_d12)+1;
                    maxindexL2a1_alt =rem(floor((maxindexL2_alt-1)/N_d12),n2long)+1;
                    maxindexL2a2_alt =floor((maxindexL2_alt-1)/(N_d12*n2long))+1;

                    allind_alt=d_ind_alt + N_d12*(maxindexL2a2_alt-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*semizBind;
                    Policy4_ford3_alt(1,:,semizblock,e_c,d3_c)=d_ind_alt;
                    Policy4_ford3_alt(2,:,semizblock,e_c,d3_c)=midpoint_alt(allind_alt);
                    Policy4_ford3_alt(3,:,semizblock,e_c,d3_c)=maxindexL2a2_alt;
                    Policy4_ford3_alt(4,:,semizblock,e_c,d3_c)=maxindexL2a1_alt;

                    linidx_lower_alt=d_ind_alt                   + N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*semizBind;
                    linidx_upper_alt=d_ind_alt + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*semizBind;
                    isInfLower_alt   =(ReturnMatrix_ii_d3e_alt(linidx_lower_alt)==-Inf);
                    isInfUpper_alt   =(ReturnMatrix_ii_d3e_alt(linidx_upper_alt)==-Inf);
                    inLowerStrict_alt=(maxindexL2a1_alt>=2)         & (maxindexL2a1_alt<=n2short+1);
                    inUpperStrict_alt=(maxindexL2a1_alt>=n2short+3) & (maxindexL2a1_alt<=n2long-1);
                    flag_ford3_alt(:,semizblock,e_c,d3_c)=shiftdim(2 + (inLowerStrict_alt & isInfLower_alt) - (inUpperStrict_alt & isInfUpper_alt),1);

                % --- tilde pass ---
                    entireRHS_d3e_tilde=ReturnMatrix_d3e+repelem(DiscountedEV_tilde,N_d1,1,1,1,1,1,1);
                    [~,maxindex_tilde]=max(entireRHS_d3e_tilde,[],2);
                    midpoint_tilde=max(min(maxindex_tilde,N_a1-1),2);

                    a1primeindexes=(midpoint_tilde+(midpoint_tilde-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii_d3e_tilde=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_semiz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell, 3);
                    aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_semiz-1),-5);
                    entireRHS_ii_d3e_tilde=reshape(ReturnMatrix_ii_d3e_tilde+DiscountedEVinterp_tilde(aprime),[N_d12*n2long*N_a2,N_a,N_semiz]);
                    [Vtempii_tilde,maxindexL2_tilde]=max(entireRHS_ii_d3e_tilde,[],1);
                    V_ford3_tilde(:,semizblock,e_c,d3_c)=shiftdim(Vtempii_tilde,1);

                    d_ind_tilde        =rem(maxindexL2_tilde-1,N_d12)+1;
                    maxindexL2a1_tilde =rem(floor((maxindexL2_tilde-1)/N_d12),n2long)+1;
                    maxindexL2a2_tilde =floor((maxindexL2_tilde-1)/(N_d12*n2long))+1;

                    allind_tilde=d_ind_tilde + N_d12*(maxindexL2a2_tilde-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*semizBind;
                    Policy4_ford3_tilde(1,:,semizblock,e_c,d3_c)=d_ind_tilde;
                    Policy4_ford3_tilde(2,:,semizblock,e_c,d3_c)=midpoint_tilde(allind_tilde);
                    Policy4_ford3_tilde(3,:,semizblock,e_c,d3_c)=maxindexL2a2_tilde;
                    Policy4_ford3_tilde(4,:,semizblock,e_c,d3_c)=maxindexL2a1_tilde;

                    linidx_lower_tilde=d_ind_tilde                   + N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*semizBind;
                    linidx_upper_tilde=d_ind_tilde + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*semizBind;
                    isInfLower_tilde   =(ReturnMatrix_ii_d3e_tilde(linidx_lower_tilde)==-Inf);
                    isInfUpper_tilde   =(ReturnMatrix_ii_d3e_tilde(linidx_upper_tilde)==-Inf);
                    inLowerStrict_tilde=(maxindexL2a1_tilde>=2)         & (maxindexL2a1_tilde<=n2short+1);
                    inUpperStrict_tilde=(maxindexL2a1_tilde>=n2short+3) & (maxindexL2a1_tilde<=n2long-1);
                    flag_ford3_tilde(:,semizblock,e_c,d3_c)=shiftdim(2 + (inLowerStrict_tilde & isInfLower_tilde) - (inUpperStrict_tilde & isInfUpper_tilde),1);
                end
            end
        end

    elseif vfoptions.lowmemory==3 % joint bothz, inner e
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
            aprimeProbs_d3=aprimeProbs_full; % copy, as the skipinterp zeros differ by d3
            aprimeProbs_d3(skipinterp)=0;

            entireEV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % [N_d2*N_a1*N_a2,N_a3,N_bothz]
            entireEV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            entireEV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);

            EVbase_qh=reshape(entireEV,[N_d2,N_a1,N_a2,1,1,N_a3,N_bothz]);
            DiscountedEV_alt=beta*EVbase_qh;

            DiscountedEV_tilde=beta0beta*EVbase_qh;

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                DiscountedEV_z_alt=DiscountedEV_alt(:,:,:,:,:,:,z_c);
                DiscountedEVinterp_z_alt=permute(interp1(a1_grid,permute(DiscountedEV_alt(:,:,:,:,:,:,z_c),[2,1,3,4,5,6,7]),a1prime_grid(:)),[2,1,3,4,5,6,7]); % interpolate this shock only (lowmemory never holds every shock at once)
                DiscountedEV_z_tilde=DiscountedEV_tilde(:,:,:,:,:,:,z_c);
                DiscountedEVinterp_z_tilde=permute(interp1(a1_grid,permute(DiscountedEV_tilde(:,:,:,:,:,:,z_c),[2,1,3,4,5,6,7]),a1prime_grid(:)),[2,1,3,4,5,6,7]); % interpolate this shock only (lowmemory never holds every shock at once)
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);

                    ReturnMatrix_d3ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_bothz, special_n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 1);

            % --- alt pass ---
                    entireRHS_d3ze_alt=ReturnMatrix_d3ze+repelem(DiscountedEV_z_alt,N_d1,1,1,1,1,1);
                    [~,maxindex_alt]=max(entireRHS_d3ze_alt,[],2);
                    midpoint_alt=max(min(maxindex_alt,N_a1-1),2);

                    a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii_d3ze_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_bothz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                    aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4);
                    entireRHS_ii_d3ze_alt=reshape(ReturnMatrix_ii_d3ze_alt+DiscountedEVinterp_z_alt(aprime),[N_d12*n2long*N_a2,N_a]);
                    [Vtempii_alt,maxindexL2_alt]=max(entireRHS_ii_d3ze_alt,[],1);
                    V_ford3_alt(:,z_c,e_c,d3_c)=shiftdim(Vtempii_alt,1);

                    d_ind_alt        =rem(maxindexL2_alt-1,N_d12)+1;
                    maxindexL2a1_alt =rem(floor((maxindexL2_alt-1)/N_d12),n2long)+1;
                    maxindexL2a2_alt =floor((maxindexL2_alt-1)/(N_d12*n2long))+1;

                    allind_alt=d_ind_alt + N_d12*(maxindexL2a2_alt-1) + N_d12*N_a2*aind;
                    Policy4_ford3_alt(1,:,z_c,e_c,d3_c)=d_ind_alt;
                    Policy4_ford3_alt(2,:,z_c,e_c,d3_c)=midpoint_alt(allind_alt);
                    Policy4_ford3_alt(3,:,z_c,e_c,d3_c)=maxindexL2a2_alt;
                    Policy4_ford3_alt(4,:,z_c,e_c,d3_c)=maxindexL2a1_alt;

                    linidx_lower_alt=d_ind_alt                   + N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind;
                    linidx_upper_alt=d_ind_alt + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind;
                    isInfLower_alt   =(ReturnMatrix_ii_d3ze_alt(linidx_lower_alt)==-Inf);
                    isInfUpper_alt   =(ReturnMatrix_ii_d3ze_alt(linidx_upper_alt)==-Inf);
                    inLowerStrict_alt=(maxindexL2a1_alt>=2)         & (maxindexL2a1_alt<=n2short+1);
                    inUpperStrict_alt=(maxindexL2a1_alt>=n2short+3) & (maxindexL2a1_alt<=n2long-1);
                    flag_ford3_alt(:,z_c,e_c,d3_c)=shiftdim(2 + (inLowerStrict_alt & isInfLower_alt) - (inUpperStrict_alt & isInfUpper_alt),1);

            % --- tilde pass ---
                    entireRHS_d3ze_tilde=ReturnMatrix_d3ze+repelem(DiscountedEV_z_tilde,N_d1,1,1,1,1,1);
                    [~,maxindex_tilde]=max(entireRHS_d3ze_tilde,[],2);
                    midpoint_tilde=max(min(maxindex_tilde,N_a1-1),2);

                    a1primeindexes=(midpoint_tilde+(midpoint_tilde-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii_d3ze_tilde=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_bothz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                    aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4);
                    entireRHS_ii_d3ze_tilde=reshape(ReturnMatrix_ii_d3ze_tilde+DiscountedEVinterp_z_tilde(aprime),[N_d12*n2long*N_a2,N_a]);
                    [Vtempii_tilde,maxindexL2_tilde]=max(entireRHS_ii_d3ze_tilde,[],1);
                    V_ford3_tilde(:,z_c,e_c,d3_c)=shiftdim(Vtempii_tilde,1);

                    d_ind_tilde        =rem(maxindexL2_tilde-1,N_d12)+1;
                    maxindexL2a1_tilde =rem(floor((maxindexL2_tilde-1)/N_d12),n2long)+1;
                    maxindexL2a2_tilde =floor((maxindexL2_tilde-1)/(N_d12*n2long))+1;

                    allind_tilde=d_ind_tilde + N_d12*(maxindexL2a2_tilde-1) + N_d12*N_a2*aind;
                    Policy4_ford3_tilde(1,:,z_c,e_c,d3_c)=d_ind_tilde;
                    Policy4_ford3_tilde(2,:,z_c,e_c,d3_c)=midpoint_tilde(allind_tilde);
                    Policy4_ford3_tilde(3,:,z_c,e_c,d3_c)=maxindexL2a2_tilde;
                    Policy4_ford3_tilde(4,:,z_c,e_c,d3_c)=maxindexL2a1_tilde;

                    linidx_lower_tilde=d_ind_tilde                   + N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind;
                    linidx_upper_tilde=d_ind_tilde + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind;
                    isInfLower_tilde   =(ReturnMatrix_ii_d3ze_tilde(linidx_lower_tilde)==-Inf);
                    isInfUpper_tilde   =(ReturnMatrix_ii_d3ze_tilde(linidx_upper_tilde)==-Inf);
                    inLowerStrict_tilde=(maxindexL2a1_tilde>=2)         & (maxindexL2a1_tilde<=n2short+1);
                    inUpperStrict_tilde=(maxindexL2a1_tilde>=n2short+3) & (maxindexL2a1_tilde<=n2long-1);
                    flag_ford3_tilde(:,z_c,e_c,d3_c)=shiftdim(2 + (inLowerStrict_tilde & isInfLower_tilde) - (inUpperStrict_tilde & isInfUpper_tilde),1);
                end
            end
        end
    end

    % Max over d3 and unpack
    % Max over d3 (alt)
    [V_jj,maxindex]=max(V_ford3_alt,[],4);
    Valt(:,:,:,N_j)=V_jj;
    Policyalt(2,:,:,:,N_j)=shiftdim(maxindex,-1); % d3
    maxindex=reshape(maxindex,[N_a*N_bothz*N_e,1]);
    temp=4*((1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)-1);
    Policyalt(1,:,:,:,N_j)=reshape(Policy4_ford3_alt(1+temp),[1,N_a,N_bothz,N_e]); % d12
    Policyalt(3,:,:,:,N_j)=reshape(Policy4_ford3_alt(2+temp),[1,N_a,N_bothz,N_e]); % a1prime midpoint
    Policyalt(4,:,:,:,N_j)=reshape(Policy4_ford3_alt(3+temp),[1,N_a,N_bothz,N_e]); % a2prime
    Policyalt(5,:,:,:,N_j)=reshape(Policy4_ford3_alt(4+temp),[1,N_a,N_bothz,N_e]); % a1primeL2ind
    Policyalt(6,:,:,:,N_j)=reshape(flag_ford3_alt((1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)),[1,N_a,N_bothz,N_e]);

    % Max over d3 (tilde)
    [V_jj,maxindex]=max(V_ford3_tilde,[],4);
    Vtilde(:,:,:,N_j)=V_jj;
    Policy(2,:,:,:,N_j)=shiftdim(maxindex,-1); % d3
    maxindex=reshape(maxindex,[N_a*N_bothz*N_e,1]);
    temp=4*((1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)-1);
    Policy(1,:,:,:,N_j)=reshape(Policy4_ford3_tilde(1+temp),[1,N_a,N_bothz,N_e]); % d12
    Policy(3,:,:,:,N_j)=reshape(Policy4_ford3_tilde(2+temp),[1,N_a,N_bothz,N_e]); % a1prime midpoint
    Policy(4,:,:,:,N_j)=reshape(Policy4_ford3_tilde(3+temp),[1,N_a,N_bothz,N_e]); % a2prime
    Policy(5,:,:,:,N_j)=reshape(Policy4_ford3_tilde(4+temp),[1,N_a,N_bothz,N_e]); % a1primeL2ind
    Policy(6,:,:,:,N_j)=reshape(flag_ford3_tilde((1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)),[1,N_a,N_bothz,N_e]);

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

    EVpre=squeeze(sum(Valt(:,:,:,jj+1).*shiftdim(pi_e_J(:,jj+1),-2),3)); % [N_a,N_bothz]

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [a3primeIndex,a3primeProbs]=CreateExperienceAssetzFnMatrix(aprimeFn, n_d2, n_a3, n_z, d2_gridvals, a3_grid, z_gridvals_J(:,:,jj), aprimeFnParamsVec,2);
    % a3primeIndex/a3primeProbs are [N_d2,N_a3,N_z] (lower grid point index and its weight)

    a1_col=repmat(repelem((1:N_a1)',N_d2,1),N_a2,1);
    a2_col=repelem((0:N_a2-1)',N_d2*N_a1,1);
    a3pIdx_repd=repmat(a3primeIndex,N_a1*N_a2,1,1);
    aprimeIndex     =a1_col + N_a1*a2_col + N_a1*N_a2*(a3pIdx_repd-1); % [N_d2*N_a1*N_a2,N_a3,N_z]
    aprimeplus1Index=a1_col + N_a1*a2_col + N_a1*N_a2*a3pIdx_repd;
    aprimeProbs=repmat(a3primeProbs,N_a1*N_a2,1,1);
    % expand the current z dependence to bothz (semiz fastest)
    aprimeIndex_full=repelem(aprimeIndex,1,1,N_semiz); % [N_d2*N_a1*N_a2,N_a3,N_bothz]
    aprimeplus1Index_full=repelem(aprimeplus1Index,1,1,N_semiz);
    aprimeProbs_full=repelem(aprimeProbs,1,1,N_semiz);

    if vfoptions.lowmemory==0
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
            aprimeProbs_d3=aprimeProbs_full; % copy, as the skipinterp zeros differ by d3
            aprimeProbs_d3(skipinterp)=0;

            entireEV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % [N_d2*N_a1*N_a2,N_a3,N_bothz]
            entireEV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            entireEV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);

            EVbase_qh=reshape(entireEV,[N_d2,N_a1,N_a2,1,1,N_a3,N_bothz]);
            DiscountedEV_alt=beta*EVbase_qh;
            DiscountedEVinterp_alt=permute(interp1(a1_grid,permute(DiscountedEV_alt,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

            DiscountedEV_tilde=beta0beta*EVbase_qh;
            DiscountedEVinterp_tilde=permute(interp1(a1_grid,permute(DiscountedEV_tilde,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

            ReturnMatrix_d3=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 1);

            % --- alt pass ---
            entireRHS_d3_alt=ReturnMatrix_d3+repelem(DiscountedEV_alt,N_d1,1,1,1,1,1,1); % broadcasts over e
            [~,maxindex_alt]=max(entireRHS_d3_alt,[],2);
            midpoint_alt=max(min(maxindex_alt,N_a1-1),2);

            a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii_d3_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 3);
            aprimez=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_bothz-1),-5);
            entireRHS_ii_d3_alt=reshape(ReturnMatrix_ii_d3_alt+DiscountedEVinterp_alt(aprimez),[N_d12*n2long*N_a2,N_a,N_bothz,N_e]); % broadcasts over e
            [Vtempii_alt,maxindexL2_alt]=max(entireRHS_ii_d3_alt,[],1);
            V_ford3_alt(:,:,:,d3_c)=shiftdim(Vtempii_alt,1);

            d_ind_alt        =rem(maxindexL2_alt-1,N_d12)+1;
            maxindexL2a1_alt =rem(floor((maxindexL2_alt-1)/N_d12),n2long)+1;
            maxindexL2a2_alt =floor((maxindexL2_alt-1)/(N_d12*n2long))+1;

            allind_alt=d_ind_alt + N_d12*(maxindexL2a2_alt-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*bothzBind + N_d12*N_a2*N_a*N_bothz*eBind;
            Policy4_ford3_alt(1,:,:,:,d3_c)=d_ind_alt;
            Policy4_ford3_alt(2,:,:,:,d3_c)=midpoint_alt(allind_alt);
            Policy4_ford3_alt(3,:,:,:,d3_c)=maxindexL2a2_alt;
            Policy4_ford3_alt(4,:,:,:,d3_c)=maxindexL2a1_alt;

            linidx_lower_alt=d_ind_alt                   + N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind + N_d12*n2long*N_a2*N_a*N_bothz*eBind;
            linidx_upper_alt=d_ind_alt + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind + N_d12*n2long*N_a2*N_a*N_bothz*eBind;
            isInfLower_alt   =(ReturnMatrix_ii_d3_alt(linidx_lower_alt)==-Inf);
            isInfUpper_alt   =(ReturnMatrix_ii_d3_alt(linidx_upper_alt)==-Inf);
            inLowerStrict_alt=(maxindexL2a1_alt>=2)         & (maxindexL2a1_alt<=n2short+1);
            inUpperStrict_alt=(maxindexL2a1_alt>=n2short+3) & (maxindexL2a1_alt<=n2long-1);
            flag_ford3_alt(:,:,:,d3_c)=shiftdim(2 + (inLowerStrict_alt & isInfLower_alt) - (inUpperStrict_alt & isInfUpper_alt),1);

            % --- tilde pass ---
            entireRHS_d3_tilde=ReturnMatrix_d3+repelem(DiscountedEV_tilde,N_d1,1,1,1,1,1,1); % broadcasts over e
            [~,maxindex_tilde]=max(entireRHS_d3_tilde,[],2);
            midpoint_tilde=max(min(maxindex_tilde,N_a1-1),2);

            a1primeindexes=(midpoint_tilde+(midpoint_tilde-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii_d3_tilde=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 3);
            aprimez=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_bothz-1),-5);
            entireRHS_ii_d3_tilde=reshape(ReturnMatrix_ii_d3_tilde+DiscountedEVinterp_tilde(aprimez),[N_d12*n2long*N_a2,N_a,N_bothz,N_e]); % broadcasts over e
            [Vtempii_tilde,maxindexL2_tilde]=max(entireRHS_ii_d3_tilde,[],1);
            V_ford3_tilde(:,:,:,d3_c)=shiftdim(Vtempii_tilde,1);

            d_ind_tilde        =rem(maxindexL2_tilde-1,N_d12)+1;
            maxindexL2a1_tilde =rem(floor((maxindexL2_tilde-1)/N_d12),n2long)+1;
            maxindexL2a2_tilde =floor((maxindexL2_tilde-1)/(N_d12*n2long))+1;

            allind_tilde=d_ind_tilde + N_d12*(maxindexL2a2_tilde-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*bothzBind + N_d12*N_a2*N_a*N_bothz*eBind;
            Policy4_ford3_tilde(1,:,:,:,d3_c)=d_ind_tilde;
            Policy4_ford3_tilde(2,:,:,:,d3_c)=midpoint_tilde(allind_tilde);
            Policy4_ford3_tilde(3,:,:,:,d3_c)=maxindexL2a2_tilde;
            Policy4_ford3_tilde(4,:,:,:,d3_c)=maxindexL2a1_tilde;

            linidx_lower_tilde=d_ind_tilde                   + N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind + N_d12*n2long*N_a2*N_a*N_bothz*eBind;
            linidx_upper_tilde=d_ind_tilde + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind + N_d12*n2long*N_a2*N_a*N_bothz*eBind;
            isInfLower_tilde   =(ReturnMatrix_ii_d3_tilde(linidx_lower_tilde)==-Inf);
            isInfUpper_tilde   =(ReturnMatrix_ii_d3_tilde(linidx_upper_tilde)==-Inf);
            inLowerStrict_tilde=(maxindexL2a1_tilde>=2)         & (maxindexL2a1_tilde<=n2short+1);
            inUpperStrict_tilde=(maxindexL2a1_tilde>=n2short+3) & (maxindexL2a1_tilde<=n2long-1);
            flag_ford3_tilde(:,:,:,d3_c)=shiftdim(2 + (inLowerStrict_tilde & isInfLower_tilde) - (inUpperStrict_tilde & isInfUpper_tilde),1);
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
            aprimeProbs_d3=aprimeProbs_full; % copy, as the skipinterp zeros differ by d3
            aprimeProbs_d3(skipinterp)=0;

            entireEV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % [N_d2*N_a1*N_a2,N_a3,N_bothz]
            entireEV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            entireEV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);

            EVbase_qh=reshape(entireEV,[N_d2,N_a1,N_a2,1,1,N_a3,N_bothz]);
            DiscountedEV_alt=beta*EVbase_qh;
            DiscountedEVinterp_alt=permute(interp1(a1_grid,permute(DiscountedEV_alt,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

            DiscountedEV_tilde=beta0beta*EVbase_qh;
            DiscountedEVinterp_tilde=permute(interp1(a1_grid,permute(DiscountedEV_tilde,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);

                ReturnMatrix_d3e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, special_n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 1);

            % --- alt pass ---
                entireRHS_d3e_alt=ReturnMatrix_d3e+repelem(DiscountedEV_alt,N_d1,1,1,1,1,1,1);
                [~,maxindex_alt]=max(entireRHS_d3e_alt,[],2);
                midpoint_alt=max(min(maxindex_alt,N_a1-1),2);

                a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii_d3e_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 3);
                aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_bothz-1),-5);
                entireRHS_ii_d3e_alt=reshape(ReturnMatrix_ii_d3e_alt+DiscountedEVinterp_alt(aprime),[N_d12*n2long*N_a2,N_a,N_bothz]);
                [Vtempii_alt,maxindexL2_alt]=max(entireRHS_ii_d3e_alt,[],1);
                V_ford3_alt(:,:,e_c,d3_c)=shiftdim(Vtempii_alt,1);

                d_ind_alt        =rem(maxindexL2_alt-1,N_d12)+1;
                maxindexL2a1_alt =rem(floor((maxindexL2_alt-1)/N_d12),n2long)+1;
                maxindexL2a2_alt =floor((maxindexL2_alt-1)/(N_d12*n2long))+1;

                allind_alt=d_ind_alt + N_d12*(maxindexL2a2_alt-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*bothzBind;
                Policy4_ford3_alt(1,:,:,e_c,d3_c)=d_ind_alt;
                Policy4_ford3_alt(2,:,:,e_c,d3_c)=midpoint_alt(allind_alt);
                Policy4_ford3_alt(3,:,:,e_c,d3_c)=maxindexL2a2_alt;
                Policy4_ford3_alt(4,:,:,e_c,d3_c)=maxindexL2a1_alt;

                linidx_lower_alt=d_ind_alt                   + N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind;
                linidx_upper_alt=d_ind_alt + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind;
                isInfLower_alt   =(ReturnMatrix_ii_d3e_alt(linidx_lower_alt)==-Inf);
                isInfUpper_alt   =(ReturnMatrix_ii_d3e_alt(linidx_upper_alt)==-Inf);
                inLowerStrict_alt=(maxindexL2a1_alt>=2)         & (maxindexL2a1_alt<=n2short+1);
                inUpperStrict_alt=(maxindexL2a1_alt>=n2short+3) & (maxindexL2a1_alt<=n2long-1);
                flag_ford3_alt(:,:,e_c,d3_c)=shiftdim(2 + (inLowerStrict_alt & isInfLower_alt) - (inUpperStrict_alt & isInfUpper_alt),1);

            % --- tilde pass ---
                entireRHS_d3e_tilde=ReturnMatrix_d3e+repelem(DiscountedEV_tilde,N_d1,1,1,1,1,1,1);
                [~,maxindex_tilde]=max(entireRHS_d3e_tilde,[],2);
                midpoint_tilde=max(min(maxindex_tilde,N_a1-1),2);

                a1primeindexes=(midpoint_tilde+(midpoint_tilde-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii_d3e_tilde=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, n_bothz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 3);
                aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_bothz-1),-5);
                entireRHS_ii_d3e_tilde=reshape(ReturnMatrix_ii_d3e_tilde+DiscountedEVinterp_tilde(aprime),[N_d12*n2long*N_a2,N_a,N_bothz]);
                [Vtempii_tilde,maxindexL2_tilde]=max(entireRHS_ii_d3e_tilde,[],1);
                V_ford3_tilde(:,:,e_c,d3_c)=shiftdim(Vtempii_tilde,1);

                d_ind_tilde        =rem(maxindexL2_tilde-1,N_d12)+1;
                maxindexL2a1_tilde =rem(floor((maxindexL2_tilde-1)/N_d12),n2long)+1;
                maxindexL2a2_tilde =floor((maxindexL2_tilde-1)/(N_d12*n2long))+1;

                allind_tilde=d_ind_tilde + N_d12*(maxindexL2a2_tilde-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*bothzBind;
                Policy4_ford3_tilde(1,:,:,e_c,d3_c)=d_ind_tilde;
                Policy4_ford3_tilde(2,:,:,e_c,d3_c)=midpoint_tilde(allind_tilde);
                Policy4_ford3_tilde(3,:,:,e_c,d3_c)=maxindexL2a2_tilde;
                Policy4_ford3_tilde(4,:,:,e_c,d3_c)=maxindexL2a1_tilde;

                linidx_lower_tilde=d_ind_tilde                   + N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind;
                linidx_upper_tilde=d_ind_tilde + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*bothzBind;
                isInfLower_tilde   =(ReturnMatrix_ii_d3e_tilde(linidx_lower_tilde)==-Inf);
                isInfUpper_tilde   =(ReturnMatrix_ii_d3e_tilde(linidx_upper_tilde)==-Inf);
                inLowerStrict_tilde=(maxindexL2a1_tilde>=2)         & (maxindexL2a1_tilde<=n2short+1);
                inUpperStrict_tilde=(maxindexL2a1_tilde>=n2short+3) & (maxindexL2a1_tilde<=n2long-1);
                flag_ford3_tilde(:,:,e_c,d3_c)=shiftdim(2 + (inLowerStrict_tilde & isInfLower_tilde) - (inUpperStrict_tilde & isInfUpper_tilde),1);
            end
        end

    elseif vfoptions.lowmemory==2 % outer z (markov), inner e, vectorize semiz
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
                EV=reshape(EV,[N_a,1,N_semiz]);
                EV_2D=reshape(EV,[N_a,N_semiz]);

                semizblock_offset=N_a*reshape(0:N_semiz-1,[1,1,N_semiz]);
                EV1=EV_2D(aprimeIndex_full(:,:,semizblock)+semizblock_offset);
                EV2=EV_2D(aprimeplus1Index_full(:,:,semizblock)+semizblock_offset);

                skipinterp=(EV1==EV2);
                aprimeProbs_z=aprimeProbs_full(:,:,semizblock); % copy, as the skipinterp zeros differ by (d3,z)
                aprimeProbs_z(skipinterp)=0;

                entireEV_z=EV1.*aprimeProbs_z+EV2.*(1-aprimeProbs_z); % [N_d2*N_a1*N_a2,N_a3,N_semiz]
                entireEV_z(aprimeProbs_z==0)=EV2(aprimeProbs_z==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
                entireEV_z(aprimeProbs_z==1)=EV1(aprimeProbs_z==1);

                EVbase_qh=reshape(entireEV_z,[N_d2,N_a1,N_a2,1,1,N_a3,N_semiz]);
                DiscountedEV_alt=beta*EVbase_qh;
                DiscountedEVinterp_alt=permute(interp1(a1_grid,permute(DiscountedEV_alt,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

                DiscountedEV_tilde=beta0beta*EVbase_qh;
                DiscountedEVinterp_tilde=permute(interp1(a1_grid,permute(DiscountedEV_tilde,[2,1,3,4,5,6,7]),a1prime_grid),[2,1,3,4,5,6,7]);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);

                    ReturnMatrix_d3e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_semiz, special_n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell, 1);

                % --- alt pass ---
                    entireRHS_d3e_alt=ReturnMatrix_d3e+repelem(DiscountedEV_alt,N_d1,1,1,1,1,1,1);
                    [~,maxindex_alt]=max(entireRHS_d3e_alt,[],2);
                    midpoint_alt=max(min(maxindex_alt,N_a1-1),2);

                    a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii_d3e_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_semiz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell, 3);
                    aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_semiz-1),-5);
                    entireRHS_ii_d3e_alt=reshape(ReturnMatrix_ii_d3e_alt+DiscountedEVinterp_alt(aprime),[N_d12*n2long*N_a2,N_a,N_semiz]);
                    [Vtempii_alt,maxindexL2_alt]=max(entireRHS_ii_d3e_alt,[],1);
                    V_ford3_alt(:,semizblock,e_c,d3_c)=shiftdim(Vtempii_alt,1);

                    d_ind_alt        =rem(maxindexL2_alt-1,N_d12)+1;
                    maxindexL2a1_alt =rem(floor((maxindexL2_alt-1)/N_d12),n2long)+1;
                    maxindexL2a2_alt =floor((maxindexL2_alt-1)/(N_d12*n2long))+1;

                    allind_alt=d_ind_alt + N_d12*(maxindexL2a2_alt-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*semizBind;
                    Policy4_ford3_alt(1,:,semizblock,e_c,d3_c)=d_ind_alt;
                    Policy4_ford3_alt(2,:,semizblock,e_c,d3_c)=midpoint_alt(allind_alt);
                    Policy4_ford3_alt(3,:,semizblock,e_c,d3_c)=maxindexL2a2_alt;
                    Policy4_ford3_alt(4,:,semizblock,e_c,d3_c)=maxindexL2a1_alt;

                    linidx_lower_alt=d_ind_alt                   + N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*semizBind;
                    linidx_upper_alt=d_ind_alt + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*semizBind;
                    isInfLower_alt   =(ReturnMatrix_ii_d3e_alt(linidx_lower_alt)==-Inf);
                    isInfUpper_alt   =(ReturnMatrix_ii_d3e_alt(linidx_upper_alt)==-Inf);
                    inLowerStrict_alt=(maxindexL2a1_alt>=2)         & (maxindexL2a1_alt<=n2short+1);
                    inUpperStrict_alt=(maxindexL2a1_alt>=n2short+3) & (maxindexL2a1_alt<=n2long-1);
                    flag_ford3_alt(:,semizblock,e_c,d3_c)=shiftdim(2 + (inLowerStrict_alt & isInfLower_alt) - (inUpperStrict_alt & isInfUpper_alt),1);

                % --- tilde pass ---
                    entireRHS_d3e_tilde=ReturnMatrix_d3e+repelem(DiscountedEV_tilde,N_d1,1,1,1,1,1,1);
                    [~,maxindex_tilde]=max(entireRHS_d3e_tilde,[],2);
                    midpoint_tilde=max(min(maxindex_tilde,N_a1-1),2);

                    a1primeindexes=(midpoint_tilde+(midpoint_tilde-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii_d3e_tilde=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_semiz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell, 3);
                    aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1fine*N_a2*N_a3*shiftdim((0:1:N_semiz-1),-5);
                    entireRHS_ii_d3e_tilde=reshape(ReturnMatrix_ii_d3e_tilde+DiscountedEVinterp_tilde(aprime),[N_d12*n2long*N_a2,N_a,N_semiz]);
                    [Vtempii_tilde,maxindexL2_tilde]=max(entireRHS_ii_d3e_tilde,[],1);
                    V_ford3_tilde(:,semizblock,e_c,d3_c)=shiftdim(Vtempii_tilde,1);

                    d_ind_tilde        =rem(maxindexL2_tilde-1,N_d12)+1;
                    maxindexL2a1_tilde =rem(floor((maxindexL2_tilde-1)/N_d12),n2long)+1;
                    maxindexL2a2_tilde =floor((maxindexL2_tilde-1)/(N_d12*n2long))+1;

                    allind_tilde=d_ind_tilde + N_d12*(maxindexL2a2_tilde-1) + N_d12*N_a2*aind + N_d12*N_a2*N_a*semizBind;
                    Policy4_ford3_tilde(1,:,semizblock,e_c,d3_c)=d_ind_tilde;
                    Policy4_ford3_tilde(2,:,semizblock,e_c,d3_c)=midpoint_tilde(allind_tilde);
                    Policy4_ford3_tilde(3,:,semizblock,e_c,d3_c)=maxindexL2a2_tilde;
                    Policy4_ford3_tilde(4,:,semizblock,e_c,d3_c)=maxindexL2a1_tilde;

                    linidx_lower_tilde=d_ind_tilde                   + N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*semizBind;
                    linidx_upper_tilde=d_ind_tilde + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind + N_d12*n2long*N_a2*N_a*semizBind;
                    isInfLower_tilde   =(ReturnMatrix_ii_d3e_tilde(linidx_lower_tilde)==-Inf);
                    isInfUpper_tilde   =(ReturnMatrix_ii_d3e_tilde(linidx_upper_tilde)==-Inf);
                    inLowerStrict_tilde=(maxindexL2a1_tilde>=2)         & (maxindexL2a1_tilde<=n2short+1);
                    inUpperStrict_tilde=(maxindexL2a1_tilde>=n2short+3) & (maxindexL2a1_tilde<=n2long-1);
                    flag_ford3_tilde(:,semizblock,e_c,d3_c)=shiftdim(2 + (inLowerStrict_tilde & isInfLower_tilde) - (inUpperStrict_tilde & isInfUpper_tilde),1);
                end
            end
        end

    elseif vfoptions.lowmemory==3 % joint bothz, inner e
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
            aprimeProbs_d3=aprimeProbs_full; % copy, as the skipinterp zeros differ by d3
            aprimeProbs_d3(skipinterp)=0;

            entireEV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % [N_d2*N_a1*N_a2,N_a3,N_bothz]
            entireEV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            entireEV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);

            EVbase_qh=reshape(entireEV,[N_d2,N_a1,N_a2,1,1,N_a3,N_bothz]);
            DiscountedEV_alt=beta*EVbase_qh;

            DiscountedEV_tilde=beta0beta*EVbase_qh;

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);
                DiscountedEV_z_alt=DiscountedEV_alt(:,:,:,:,:,:,z_c);
                DiscountedEVinterp_z_alt=permute(interp1(a1_grid,permute(DiscountedEV_alt(:,:,:,:,:,:,z_c),[2,1,3,4,5,6,7]),a1prime_grid(:)),[2,1,3,4,5,6,7]); % interpolate this shock only (lowmemory never holds every shock at once)
                DiscountedEV_z_tilde=DiscountedEV_tilde(:,:,:,:,:,:,z_c);
                DiscountedEVinterp_z_tilde=permute(interp1(a1_grid,permute(DiscountedEV_tilde(:,:,:,:,:,:,z_c),[2,1,3,4,5,6,7]),a1prime_grid(:)),[2,1,3,4,5,6,7]); % interpolate this shock only (lowmemory never holds every shock at once)
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);

                    ReturnMatrix_d3ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_bothz, special_n_e, d123_gridvals_val, a1_grid, a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 1);

            % --- alt pass ---
                    entireRHS_d3ze_alt=ReturnMatrix_d3ze+repelem(DiscountedEV_z_alt,N_d1,1,1,1,1,1);
                    [~,maxindex_alt]=max(entireRHS_d3ze_alt,[],2);
                    midpoint_alt=max(min(maxindex_alt,N_a1-1),2);

                    a1primeindexes=(midpoint_alt+(midpoint_alt-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii_d3ze_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_bothz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                    aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4);
                    entireRHS_ii_d3ze_alt=reshape(ReturnMatrix_ii_d3ze_alt+DiscountedEVinterp_z_alt(aprime),[N_d12*n2long*N_a2,N_a]);
                    [Vtempii_alt,maxindexL2_alt]=max(entireRHS_ii_d3ze_alt,[],1);
                    V_ford3_alt(:,z_c,e_c,d3_c)=shiftdim(Vtempii_alt,1);

                    d_ind_alt        =rem(maxindexL2_alt-1,N_d12)+1;
                    maxindexL2a1_alt =rem(floor((maxindexL2_alt-1)/N_d12),n2long)+1;
                    maxindexL2a2_alt =floor((maxindexL2_alt-1)/(N_d12*n2long))+1;

                    allind_alt=d_ind_alt + N_d12*(maxindexL2a2_alt-1) + N_d12*N_a2*aind;
                    Policy4_ford3_alt(1,:,z_c,e_c,d3_c)=d_ind_alt;
                    Policy4_ford3_alt(2,:,z_c,e_c,d3_c)=midpoint_alt(allind_alt);
                    Policy4_ford3_alt(3,:,z_c,e_c,d3_c)=maxindexL2a2_alt;
                    Policy4_ford3_alt(4,:,z_c,e_c,d3_c)=maxindexL2a1_alt;

                    linidx_lower_alt=d_ind_alt                   + N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind;
                    linidx_upper_alt=d_ind_alt + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_alt-1) + N_d12*n2long*N_a2*aind;
                    isInfLower_alt   =(ReturnMatrix_ii_d3ze_alt(linidx_lower_alt)==-Inf);
                    isInfUpper_alt   =(ReturnMatrix_ii_d3ze_alt(linidx_upper_alt)==-Inf);
                    inLowerStrict_alt=(maxindexL2a1_alt>=2)         & (maxindexL2a1_alt<=n2short+1);
                    inUpperStrict_alt=(maxindexL2a1_alt>=n2short+3) & (maxindexL2a1_alt<=n2long-1);
                    flag_ford3_alt(:,z_c,e_c,d3_c)=shiftdim(2 + (inLowerStrict_alt & isInfLower_alt) - (inUpperStrict_alt & isInfUpper_alt),1);

            % --- tilde pass ---
                    entireRHS_d3ze_tilde=ReturnMatrix_d3ze+repelem(DiscountedEV_z_tilde,N_d1,1,1,1,1,1);
                    [~,maxindex_tilde]=max(entireRHS_d3ze_tilde,[],2);
                    midpoint_tilde=max(min(maxindex_tilde,N_a1-1),2);

                    a1primeindexes=(midpoint_tilde+(midpoint_tilde-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii_d3ze_tilde=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, [n_d2,1], n_a2, n_a3, special_n_bothz, special_n_e, d123_gridvals_val, a1prime_grid(a1primeindexes), a2_gridvals, a1_grid, a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                    aprime=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1fine*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1fine*N_a2*shiftdim((0:1:N_a3-1),-4);
                    entireRHS_ii_d3ze_tilde=reshape(ReturnMatrix_ii_d3ze_tilde+DiscountedEVinterp_z_tilde(aprime),[N_d12*n2long*N_a2,N_a]);
                    [Vtempii_tilde,maxindexL2_tilde]=max(entireRHS_ii_d3ze_tilde,[],1);
                    V_ford3_tilde(:,z_c,e_c,d3_c)=shiftdim(Vtempii_tilde,1);

                    d_ind_tilde        =rem(maxindexL2_tilde-1,N_d12)+1;
                    maxindexL2a1_tilde =rem(floor((maxindexL2_tilde-1)/N_d12),n2long)+1;
                    maxindexL2a2_tilde =floor((maxindexL2_tilde-1)/(N_d12*n2long))+1;

                    allind_tilde=d_ind_tilde + N_d12*(maxindexL2a2_tilde-1) + N_d12*N_a2*aind;
                    Policy4_ford3_tilde(1,:,z_c,e_c,d3_c)=d_ind_tilde;
                    Policy4_ford3_tilde(2,:,z_c,e_c,d3_c)=midpoint_tilde(allind_tilde);
                    Policy4_ford3_tilde(3,:,z_c,e_c,d3_c)=maxindexL2a2_tilde;
                    Policy4_ford3_tilde(4,:,z_c,e_c,d3_c)=maxindexL2a1_tilde;

                    linidx_lower_tilde=d_ind_tilde                   + N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind;
                    linidx_upper_tilde=d_ind_tilde + N_d12*(n2long-1)+ N_d12*n2long*(maxindexL2a2_tilde-1) + N_d12*n2long*N_a2*aind;
                    isInfLower_tilde   =(ReturnMatrix_ii_d3ze_tilde(linidx_lower_tilde)==-Inf);
                    isInfUpper_tilde   =(ReturnMatrix_ii_d3ze_tilde(linidx_upper_tilde)==-Inf);
                    inLowerStrict_tilde=(maxindexL2a1_tilde>=2)         & (maxindexL2a1_tilde<=n2short+1);
                    inUpperStrict_tilde=(maxindexL2a1_tilde>=n2short+3) & (maxindexL2a1_tilde<=n2long-1);
                    flag_ford3_tilde(:,z_c,e_c,d3_c)=shiftdim(2 + (inLowerStrict_tilde & isInfLower_tilde) - (inUpperStrict_tilde & isInfUpper_tilde),1);
                end
            end
        end
    end

    % Max over d3 and unpack
    % Max over d3 (alt)
    [V_jj,maxindex]=max(V_ford3_alt,[],4);
    Valt(:,:,:,jj)=V_jj;
    Policyalt(2,:,:,:,jj)=shiftdim(maxindex,-1); % d3
    maxindex=reshape(maxindex,[N_a*N_bothz*N_e,1]);
    temp=4*((1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)-1);
    Policyalt(1,:,:,:,jj)=reshape(Policy4_ford3_alt(1+temp),[1,N_a,N_bothz,N_e]); % d12
    Policyalt(3,:,:,:,jj)=reshape(Policy4_ford3_alt(2+temp),[1,N_a,N_bothz,N_e]); % a1prime midpoint
    Policyalt(4,:,:,:,jj)=reshape(Policy4_ford3_alt(3+temp),[1,N_a,N_bothz,N_e]); % a2prime
    Policyalt(5,:,:,:,jj)=reshape(Policy4_ford3_alt(4+temp),[1,N_a,N_bothz,N_e]); % a1primeL2ind
    Policyalt(6,:,:,:,jj)=reshape(flag_ford3_alt((1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)),[1,N_a,N_bothz,N_e]);

    % Max over d3 (tilde)
    [V_jj,maxindex]=max(V_ford3_tilde,[],4);
    Vtilde(:,:,:,jj)=V_jj;
    Policy(2,:,:,:,jj)=shiftdim(maxindex,-1); % d3
    maxindex=reshape(maxindex,[N_a*N_bothz*N_e,1]);
    temp=4*((1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)-1);
    Policy(1,:,:,:,jj)=reshape(Policy4_ford3_tilde(1+temp),[1,N_a,N_bothz,N_e]); % d12
    Policy(3,:,:,:,jj)=reshape(Policy4_ford3_tilde(2+temp),[1,N_a,N_bothz,N_e]); % a1prime midpoint
    Policy(4,:,:,:,jj)=reshape(Policy4_ford3_tilde(3+temp),[1,N_a,N_bothz,N_e]); % a2prime
    Policy(5,:,:,:,jj)=reshape(Policy4_ford3_tilde(4+temp),[1,N_a,N_bothz,N_e]); % a1primeL2ind
    Policy(6,:,:,:,jj)=reshape(flag_ford3_tilde((1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(maxindex-1)),[1,N_a,N_bothz,N_e]);

end


%% Switch from midpoint to lower grid index
adjust=(Policy(5,:,:,:,:)<1+n2short+1);
Policy(3,:,:,:,:)=Policy(3,:,:,:,:)-adjust;
Policy(5,:,:,:,:)=Policy(5,:,:,:,:)-(n2short+1)*(~adjust);

adjustalt=(Policyalt(5,:,:,:,:)<1+n2short+1);
Policyalt(3,:,:,:,:)=Policyalt(3,:,:,:,:)-adjustalt;
Policyalt(5,:,:,:,:)=Policyalt(5,:,:,:,:)-(n2short+1)*(~adjustalt);


end
