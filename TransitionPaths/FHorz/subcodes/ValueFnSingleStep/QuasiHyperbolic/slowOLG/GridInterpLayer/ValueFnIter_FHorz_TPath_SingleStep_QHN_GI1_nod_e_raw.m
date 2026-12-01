function [V,Policy,Policyalt,Vtilde]=ValueFnIter_FHorz_TPath_SingleStep_QHN_GI1_nod_e_raw(V,n_a,n_z,n_e,N_j, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% The V input is next period value fn (across all ages), the V output is this period.
% Naive QH: V carries Valt. Policy is QH choice (beta0*beta); Policyalt is exp choice (beta).
% Vtilde is the agent's-perspective value (beta0*beta) at the QH policy.

N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(n_e);

Policy=zeros(2,N_a,N_z,N_e,N_j,'gpuArray'); % [midpoint; aprimeL2ind]
PolicyL2flag=2*ones(1,N_a,N_z,N_e,N_j,'gpuArray');
Policyalt=zeros(2,N_a,N_z,N_e,N_j,'gpuArray');
PolicyL2flagalt=2*ones(1,N_a,N_z,N_e,N_j,'gpuArray');
Vtilde=zeros(N_a,N_z,N_e,N_j,'gpuArray');

%%
if vfoptions.lowmemory>0
    special_n_e=ones(1,length(n_e));
end
if vfoptions.lowmemory>1
    special_n_z=ones(1,length(n_z));
end
if vfoptions.lowmemory>=3
    error('vfoptions.lowmemory>=3 not supported for ValueFnIter_FHorz_TPath_SingleStep_QHN_GI1_nod_e_raw')
end

zind=shiftdim(gpuArray(0:1:N_z-1),-1);

% Grid interpolation
n2short=vfoptions.ngridinterp;
n2long=vfoptions.ngridinterp*2+3;
aprime_grid=interp1(1:1:N_a,a_grid,linspace(1,N_a,N_a+(N_a-1)*n2short));
n2aprime=length(aprime_grid);

pi_e_J=shiftdim(pi_e_J,-2); % Move to third dimension

%% j=N_j: terminal age has no continuation in TPath
Vtemp_j=V(:,:,:,N_j);

ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, N_j);

if vfoptions.lowmemory==0
    ReturnMatrix=CreateReturnFnMatrix_Disc_e(ReturnFn, 0, n_a, n_z, n_e, 0, a_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,0);
    [~,maxindex]=max(ReturnMatrix,[],1);

    midpoint=max(min(maxindex,n_a-1),2);
    aprimeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short)';
    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_gridvals_J(:,:,N_j),ReturnFnParamsCell,2);
    [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);

    isInfLower    = (ReturnMatrix_ii(1,     :,:,:) == -Inf);
    isInfUpper    = (ReturnMatrix_ii(n2long,:,:,:) == -Inf);
    inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
    inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
    PolicyL2flag(1,:,:,:,N_j) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

    V(:,:,:,N_j)=shiftdim(Vtempii,1);
    Policy(1,:,:,:,N_j)=shiftdim(squeeze(midpoint),-1);
    Policy(2,:,:,:,N_j)=shiftdim(maxindexL2,-1);

elseif vfoptions.lowmemory==1

    for e_c=1:N_e
        e_val=e_gridvals_J(e_c,:,N_j);
        ReturnMatrix_e=CreateReturnFnMatrix_Disc_e(ReturnFn, 0, n_a, n_z, special_n_e, 0, a_grid, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,0);
        [~,maxindex]=max(ReturnMatrix_e,[],1);

        midpoint=max(min(maxindex,n_a-1),2);
        aprimeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short)';
        ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_val,ReturnFnParamsCell,2);
        [Vtempii,maxindexL2]=max(ReturnMatrix_ii_e,[],1);

        isInfLower    = (ReturnMatrix_ii_e(1,     :,:) == -Inf);
        isInfUpper    = (ReturnMatrix_ii_e(n2long,:,:) == -Inf);
        inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
        inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
        PolicyL2flag(1,:,:,e_c,N_j) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

        V(:,:,e_c,N_j)=shiftdim(Vtempii,1);
        Policy(1,:,:,e_c,N_j)=shiftdim(squeeze(midpoint),-1);
        Policy(2,:,:,e_c,N_j)=shiftdim(maxindexL2,-1);
    end

elseif vfoptions.lowmemory==2

    for e_c=1:N_e
        e_val=e_gridvals_J(e_c,:,N_j);
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,N_j);
            ReturnMatrix_ze=CreateReturnFnMatrix_Disc_e(ReturnFn, 0, n_a, special_n_z, special_n_e, 0, a_grid, z_val, e_val, ReturnFnParamsCell,0);
            [~,maxindex]=max(ReturnMatrix_ze,[],1);

            midpoint=max(min(maxindex,n_a-1),2);
            aprimeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short)';
            ReturnMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,special_n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_val,e_val,ReturnFnParamsCell,2);
            [Vtempii,maxindexL2]=max(ReturnMatrix_ii_ze,[],1);

            isInfLower    = (ReturnMatrix_ii_ze(1,     :) == -Inf);
            isInfUpper    = (ReturnMatrix_ii_ze(n2long,:) == -Inf);
            inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
            inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
            PolicyL2flag(1,:,z_c,e_c,N_j) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

            V(:,z_c,e_c,N_j)=shiftdim(Vtempii,1);
            Policy(1,:,z_c,e_c,N_j)=shiftdim(squeeze(midpoint),-1);
            Policy(2,:,z_c,e_c,N_j)=shiftdim(maxindexL2,-1);
        end
    end

end

% Terminal: QH and exp discounter coincide (no continuation)
Policyalt(:,:,:,:,N_j)=Policy(:,:,:,:,N_j);
PolicyL2flagalt(1,:,:,:,N_j)=PolicyL2flag(1,:,:,:,N_j);
Vtilde(:,:,:,N_j)=V(:,:,:,N_j);

%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    beta=prod(DiscountFactorParamsVec);
    beta0=vfoptions.beta0;
    beta0beta=beta0*beta;

    VKronNext_j=Vtemp_j; % Has been presaved before it was replaced
    Vtemp_j=V(:,:,:,jj); % Grab this before it is replaced/updated

    EV=sum(VKronNext_j.*pi_e_J(1,1,:,jj+1),3);

    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=EV*pi_z_J(:,:,jj)';
    EV(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
    EV=reshape(EV,[N_a,1,N_z]);


    if vfoptions.lowmemory==0
        EVinterp=interp1(a_grid,EV,aprime_grid);
        ReturnMatrix=CreateReturnFnMatrix_Disc_e(ReturnFn, 0, n_a, n_z, n_e, 0, a_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,0);

        %% Valt (beta) -- capture Policyalt (exponential discounter's choice)
        entireRHS=ReturnMatrix+beta*EV;
        [~,maxindexalt]=max(entireRHS,[],1);
        midpointalt=max(min(maxindexalt,n_a-1),2);
        aprimeindexesalt=(midpointalt+(midpointalt-1)*n2short)+(-n2short-1:1:1+n2short)';
        ReturnMatrix_L2alt=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,n_e,aprime_grid(aprimeindexesalt),a_grid,z_gridvals_J(:,:,jj),e_gridvals_J(:,:,jj),ReturnFnParamsCell,2);
        aprimezalt=aprimeindexesalt+n2aprime*zind;
        entireRHS_L2alt=ReturnMatrix_L2alt+beta*reshape(EVinterp(aprimezalt(:)),[n2long,N_a,N_z,N_e]);
        [Vtempii,maxindexL2alt]=max(entireRHS_L2alt,[],1);

        isInfLoweralt    = (ReturnMatrix_L2alt(1,     :,:,:) == -Inf);
        isInfUpperalt    = (ReturnMatrix_L2alt(n2long,:,:,:) == -Inf);
        inLowerStrictalt = (maxindexL2alt >= 2)         & (maxindexL2alt <= n2short+1);
        inUpperStrictalt = (maxindexL2alt >= n2short+3) & (maxindexL2alt <= n2long-1);
        PolicyL2flagalt(1,:,:,:,jj) = 2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt);

        V(:,:,:,jj)=shiftdim(Vtempii,1);
        Policyalt(1,:,:,:,jj)=shiftdim(squeeze(midpointalt),-1);
        Policyalt(2,:,:,:,jj)=shiftdim(maxindexL2alt,-1);

        %% Vtilde (beta0*beta) -- capture Policy (QH choice)
        entireRHS=ReturnMatrix+beta0beta*EV;
        [~,maxindex]=max(entireRHS,[],1);
        midpoint=max(min(maxindex,n_a-1),2);
        aprimeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short)';
        ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,jj),e_gridvals_J(:,:,jj),ReturnFnParamsCell,2);
        aprimez=aprimeindexes+n2aprime*zind;
        entireRHS_L2=ReturnMatrix_L2+beta0beta*reshape(EVinterp(aprimez(:)),[n2long,N_a,N_z,N_e]);
        [Vtempii_qh,maxindexL2]=max(entireRHS_L2,[],1);

        isInfLower    = (ReturnMatrix_L2(1,     :,:,:) == -Inf);
        isInfUpper    = (ReturnMatrix_L2(n2long,:,:,:) == -Inf);
        inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
        inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
        PolicyL2flag(1,:,:,:,jj) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

        Vtilde(:,:,:,jj)=shiftdim(Vtempii_qh,1);
        Policy(1,:,:,:,jj)=shiftdim(squeeze(midpoint),-1);
        Policy(2,:,:,:,jj)=shiftdim(maxindexL2,-1);

    elseif vfoptions.lowmemory==1
        EVinterp=interp1(a_grid,EV,aprime_grid);

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            ReturnMatrix_e=CreateReturnFnMatrix_Disc_e(ReturnFn, 0, n_a, n_z, special_n_e, 0, a_grid, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,0);

            %% Valt (beta)
            entireRHS_e=ReturnMatrix_e+beta*EV;
            [~,maxindexalt]=max(entireRHS_e,[],1);
            midpointalt=max(min(maxindexalt,n_a-1),2);
            aprimeindexesalt=(midpointalt+(midpointalt-1)*n2short)+(-n2short-1:1:1+n2short)';
            ReturnMatrix_L2alt_e=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,special_n_e,aprime_grid(aprimeindexesalt),a_grid,z_gridvals_J(:,:,jj),e_val,ReturnFnParamsCell,2);
            aprimezalt=aprimeindexesalt+n2aprime*zind;
            entireRHS_L2alt_e=ReturnMatrix_L2alt_e+beta*reshape(EVinterp(aprimezalt(:)),[n2long,N_a,N_z]);
            [Vtempii,maxindexL2alt]=max(entireRHS_L2alt_e,[],1);

            isInfLoweralt    = (ReturnMatrix_L2alt_e(1,     :,:) == -Inf);
            isInfUpperalt    = (ReturnMatrix_L2alt_e(n2long,:,:) == -Inf);
            inLowerStrictalt = (maxindexL2alt >= 2)         & (maxindexL2alt <= n2short+1);
            inUpperStrictalt = (maxindexL2alt >= n2short+3) & (maxindexL2alt <= n2long-1);
            PolicyL2flagalt(1,:,:,e_c,jj) = 2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt);

            V(:,:,e_c,jj)=shiftdim(Vtempii,1);
            Policyalt(1,:,:,e_c,jj)=shiftdim(squeeze(midpointalt),-1);
            Policyalt(2,:,:,e_c,jj)=shiftdim(maxindexL2alt,-1);

            %% Vtilde (beta0*beta)
            entireRHS_e=ReturnMatrix_e+beta0beta*EV;
            [~,maxindex]=max(entireRHS_e,[],1);
            midpoint=max(min(maxindex,n_a-1),2);
            aprimeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short)';
            ReturnMatrix_L2_e=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,jj),e_val,ReturnFnParamsCell,2);
            aprimez=aprimeindexes+n2aprime*zind;
            entireRHS_L2_e=ReturnMatrix_L2_e+beta0beta*reshape(EVinterp(aprimez(:)),[n2long,N_a,N_z]);
            [Vtempii_qh,maxindexL2]=max(entireRHS_L2_e,[],1);

            isInfLower    = (ReturnMatrix_L2_e(1,     :,:) == -Inf);
            isInfUpper    = (ReturnMatrix_L2_e(n2long,:,:) == -Inf);
            inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
            inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
            PolicyL2flag(1,:,:,e_c,jj) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

            Vtilde(:,:,e_c,jj)=shiftdim(Vtempii_qh,1);
            Policy(1,:,:,e_c,jj)=shiftdim(squeeze(midpoint),-1);
            Policy(2,:,:,e_c,jj)=shiftdim(maxindexL2,-1);
        end

    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,jj);
            EV_z=EV(:,:,z_c);
            EVinterp_z=interp1(a_grid,EV(:,:,z_c),aprime_grid(:)); % interpolate this shock only (lowmemory never holds every shock at once)

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);

                ReturnMatrix_ze=CreateReturnFnMatrix_Disc_e(ReturnFn, 0, n_a, special_n_z, special_n_e, 0, a_grid, z_val, e_val, ReturnFnParamsCell,0);

                %% Valt (beta)
                entireRHS_ze=ReturnMatrix_ze+beta*EV_z;
                [~,maxindexalt]=max(entireRHS_ze,[],1);
                midpointalt=max(min(maxindexalt,n_a-1),2);
                aprimeindexesalt=(midpointalt+(midpointalt-1)*n2short)+(-n2short-1:1:1+n2short)';
                ReturnMatrix_L2alt_ze=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,special_n_z,special_n_e,aprime_grid(aprimeindexesalt),a_grid,z_val,e_val,ReturnFnParamsCell,2);
                entireRHS_L2alt_ze=ReturnMatrix_L2alt_ze+beta*reshape(EVinterp_z(aprimeindexesalt(:)),[n2long,N_a]);
                [Vtempii,maxindexL2alt]=max(entireRHS_L2alt_ze,[],1);

                isInfLoweralt    = (ReturnMatrix_L2alt_ze(1,     :) == -Inf);
                isInfUpperalt    = (ReturnMatrix_L2alt_ze(n2long,:) == -Inf);
                inLowerStrictalt = (maxindexL2alt >= 2)         & (maxindexL2alt <= n2short+1);
                inUpperStrictalt = (maxindexL2alt >= n2short+3) & (maxindexL2alt <= n2long-1);
                PolicyL2flagalt(1,:,z_c,e_c,jj) = 2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt);

                V(:,z_c,e_c,jj)=shiftdim(Vtempii,1);
                Policyalt(1,:,z_c,e_c,jj)=shiftdim(squeeze(midpointalt),-1);
                Policyalt(2,:,z_c,e_c,jj)=shiftdim(maxindexL2alt,-1);

                %% Vtilde (beta0*beta)
                entireRHS_ze=ReturnMatrix_ze+beta0beta*EV_z;
                [~,maxindex]=max(entireRHS_ze,[],1);
                midpoint=max(min(maxindex,n_a-1),2);
                aprimeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short)';
                ReturnMatrix_L2_ze=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,special_n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_val,e_val,ReturnFnParamsCell,2);
                entireRHS_L2_ze=ReturnMatrix_L2_ze+beta0beta*reshape(EVinterp_z(aprimeindexes(:)),[n2long,N_a]);
                [Vtempii_qh,maxindexL2]=max(entireRHS_L2_ze,[],1);

                isInfLower    = (ReturnMatrix_L2_ze(1,     :) == -Inf);
                isInfUpper    = (ReturnMatrix_L2_ze(n2long,:) == -Inf);
                inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
                inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
                PolicyL2flag(1,:,z_c,e_c,jj) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

                Vtilde(:,z_c,e_c,jj)=shiftdim(Vtempii_qh,1);
                Policy(1,:,z_c,e_c,jj)=shiftdim(squeeze(midpoint),-1);
                Policy(2,:,z_c,e_c,jj)=shiftdim(maxindexL2,-1);
            end
        end
    end

end

% Currently Policy(1,:) is the midpoint, and Policy(2,:) the second layer
% (which ranges -n2short-1:1:1+n2short). It is much easier to use later if
% we switch Policy(1,:) to 'lower grid point' and then have Policy(2,:)
% counting 0:nshort+1 up from this.
adjust=(Policy(2,:,:,:,:)<1+n2short+1);
Policy(1,:,:,:,:)=Policy(1,:,:,:,:)-adjust;
Policy(2,:,:,:,:)=adjust.*Policy(2,:,:,:,:)+(1-adjust).*(Policy(2,:,:,:,:)-n2short-1);

Policy=[Policy;PolicyL2flag];

adjustalt=(Policyalt(2,:,:,:,:)<1+n2short+1);
Policyalt(1,:,:,:,:)=Policyalt(1,:,:,:,:)-adjustalt;
Policyalt(2,:,:,:,:)=adjustalt.*Policyalt(2,:,:,:,:)+(1-adjustalt).*(Policyalt(2,:,:,:,:)-n2short-1);

Policyalt=[Policyalt;PolicyL2flagalt];


end
