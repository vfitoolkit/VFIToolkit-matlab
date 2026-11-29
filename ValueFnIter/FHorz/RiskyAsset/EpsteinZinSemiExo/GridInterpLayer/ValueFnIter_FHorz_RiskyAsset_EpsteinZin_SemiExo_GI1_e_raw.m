function [V,Policy]=ValueFnIter_FHorz_RiskyAsset_EpsteinZin_SemiExo_GI1_e_raw(n_d1,n_d2,n_d3,n_d4,n_a1,n_a2,n_semiz,n_z,n_e,n_u,N_j, d1_grid, d2_grid, d3_grid, d4_grid, a1_grid, a2_grid, semiz_gridvals_J, z_gridvals_J, e_gridvals_J, u_grid, pi_semiz_J, pi_z_J, pi_e_J, pi_u, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions, sj, warmglow, ezc1,ezc2,ezc3,ezc4,ezc5,ezc6,ezc7,ezc8,ezc9)
% d1: ReturnFn but not aprimeFn
% d2: aprimeFn but not ReturnFn
% d3: both ReturnFn and aprimeFn
% d4: ReturnFn but not aprimeFn, and determines semiz transitions
% e: iid start-of-period shock (integrated out of the transformed V' before the bothz-expectation)
%
% Grid-interpolation-layer version of the Epstein-Zin riskyasset+semiz solver.
% Grafts the Epstein-Zin transforms onto ValueFnIter_FHorz_RiskyAssetSemiExo_GI1_e_raw.
% V' is transformed ((ezc4*V')^ezc5, masked) BEFORE all the expectations: the
% e- and bothz-expectations and the u-lottery act on the transformed object,
% giving one joint certainty-equivalent over (u,semiz',z',e'). See
% ValueFnIter_FHorz_RiskyAsset_EpsteinZin_SemiExo_GI1_raw for the rest of the
% transform-chain ordering under GI.

n_bothz=[n_semiz,n_z];

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d3=prod(n_d3);
N_d4=prod(n_d4);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a=N_a1*N_a2;
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);
N_e=prod(n_e);
N_u=prod(n_u);

N_d13=N_d1*N_d3;

% For aprimeFn (d2,d3)
n_d23=[n_d2,n_d3];
N_d23=N_d2*N_d3;
d23_grid=[d2_grid; d3_grid];

special_n_d4=ones(1,length(n_d4));
d4_gridvals=CreateGridvals(n_d4,d4_grid,1);

V=zeros(N_a,N_bothz,N_e,N_j,'gpuArray');
% Policy: rows (d1,d2,d3,d4,a1prime_low,L2ind,L2flag)
Policy=zeros(7,N_a,N_bothz,N_e,N_j,'gpuArray');

%%
u_grid=gpuArray(u_grid);
a2_grid=gpuArray(a2_grid);
a1_grid=gpuArray(a1_grid);
d23_grid=gpuArray(d23_grid);
a2_gridvals=CreateGridvals(n_a2,a2_grid,1);
a1_gridvals=a1_grid;
d13_gridvals=gpuArray(CreateGridvals([n_d1,n_d3],[d1_grid;d3_grid],1));

if vfoptions.lowmemory>=1
    special_n_e=ones(1,length(n_e));
end
if vfoptions.lowmemory>=2
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
end

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

% Grid interpolation
n2short=vfoptions.ngridinterp;
n2long=vfoptions.ngridinterp*2+3;
a1prime_grid=interp1(1:1:n_a1(1),a1_gridvals,linspace(1,n_a1(1),n_a1(1)+(n_a1(1)-1)*n2short));
N_a1prime=length(a1prime_grid);

aind=gpuArray(0:1:N_a-1);
zind=shiftdim(gpuArray(0:1:N_bothz-1),-3);
zindB=shiftdim(gpuArray(0:1:N_bothz-1),-1);
zeindB=zindB+N_bothz*shiftdim((0:1:N_e-1),-2);

% Preallocate per-d4 slabs
V_ford4_jj=zeros(N_a,N_bothz,N_e,N_d4,'gpuArray');
Policy_ford4_jj=zeros(N_a,N_bothz,N_e,N_d4,'gpuArray');
flag_ford4_jj=2*ones(N_a,N_bothz,N_e,N_d4,'gpuArray');
d2index_ford4_jj=ones(N_a,N_bothz,N_e,N_d4,'gpuArray');


%% j=N_j

ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);
DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
DiscountFactorParamsVec=prod(DiscountFactorParamsVec);
if vfoptions.EZoneminusbeta==1
    ezc1=1-DiscountFactorParamsVec; % Just in case it depends on age
elseif vfoptions.EZoneminusbeta==2
    ezc1=1-sj(N_j)*DiscountFactorParamsVec;
end

% If there is a warm-glow at end of the final period, evaluate the warmglowfn
% (warm-glow depends only on a2prime; the u-lottery turns it into a function of d23)
if warmglow==1
    WGParamsVec=CreateVectorFromParams(Parameters, vfoptions.WarmGlowBequestsFnParamsNames,N_j);
    WGmatrixraw=CreateWarmGlowFnMatrix_Case1_Disc_Par2(vfoptions.WarmGlowBequestsFn, n_a2, a2_grid, WGParamsVec); % This depends on a2prime
    WGmatrix=WGmatrixraw;
    WGmatrix(isfinite(WGmatrixraw))=(ezc4*WGmatrixraw(isfinite(WGmatrixraw))).^ezc5(N_j);
    WGmatrix(WGmatrixraw==0)=0; % otherwise zero to negative power is set to infinity
    WGmatrix(WGmatrixraw==-Inf)=-Inf*ezc4; % a -Inf (dead) continuation must stay infinitely bad: with ezc4=-1 the untouched -Inf would come out of ezc3*beta*(.) as +Inf

    % Switch WGmatrix from being in terms of a2prime to being in terms of d23 (in expectation because of the u shocks)
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,N_j);
    [a2primeIndex,a2primeProbs]=CreateRiskyAssetFnMatrix(aprimeFn, n_d23, n_a2, n_u, d23_grid, a2_grid, u_grid, aprimeFnParamsVec,2);
    % Seems like interpolation has trouble due to numerical precision rounding errors when the two points being interpolated are equal
    % So I will add a check for when this happens, and then overwrite those (by setting the interpolation probs to zero)
    skipinterpWG=logical(WGmatrix(a2primeIndex)==WGmatrix(a2primeIndex+1));
    aprimeProbsWG=a2primeProbs; % [N_d23,N_u]
    aprimeProbsWG(skipinterpWG)=0;
    WG1=WGmatrix(a2primeIndex).*aprimeProbsWG; % probability of lower grid point
    WG2=WGmatrix(a2primeIndex+1).*(1-aprimeProbsWG); % probability of upper grid point
    % If WG1 or WG2 is infinite, and probability is zero, we will get a nan, so get rid of these
    WG1(isnan(WG1))=0;
    WG2(isnan(WG2))=0;
    % Expectation over u (using pi_u), and then add the lower and upper
    WGmatrix=sum((WG1.*pi_u'),2)+sum((WG2.*pi_u'),2); % [N_d23,1]

    if ~isfield(vfoptions,'V_Jplus1')
        % Terminal age: the warm-glow enters INSIDE the ^ezc7 root, so build the temp4-analogue of the main loop (with no EV term)
        becareful=(WGmatrix==0);
        WGmatrix(isfinite(WGmatrix))=((1-sj(N_j))*WGmatrix(isfinite(WGmatrix)).^ezc8(N_j)).^ezc6(N_j);
        WGmatrix(becareful)=0;
    end
else
    WGmatrix=0;
end

if ~isfield(vfoptions,'V_Jplus1')
    if warmglow==1
        % Refine d2 out of the warm-glow (the only continuation term in the terminal period) [ezc9 handles the sign for the max; the warm-glow enters INSIDE the ^ezc7 root]
        [WGmatrix_onlyd3,d2index]=max(ezc9*ezc3*reshape((~isinf(WGmatrix)).*WGmatrix,[N_d2,N_d3]),[],1);
        DiscountedWGcol=DiscountFactorParamsVec*ezc9*reshape(WGmatrix_onlyd3,[N_d3,1]); % constant in a1prime (and a,bothz,e)
        DiscountedWGcol_d13=repelem(DiscountedWGcol,N_d1,1); % [N_d13,1]
    else
        WGcol=zeros(N_d3,1,'gpuArray');
        WGcol_d13=repelem(WGcol,N_d1,1); % [N_d13,1]
    end

    if vfoptions.lowmemory==0
        for d4_c=1:N_d4
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];
            ReturnMatrix_d4=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,n_bothz,n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1,0);
            if warmglow==1
                % Modify the Return Function appropriately for Epstein-Zin Preferences (pre-root; the warm-glow enters INSIDE the ^ezc7 root)
                becareful=isfinite(ReturnMatrix_d4); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                temp2=ReturnMatrix_d4;
                temp2(becareful)=ReturnMatrix_d4(becareful).^ezc2(N_j);
                entireRHS=ezc1*temp2+DiscountedWGcol_d13; % warm-glow composed INSIDE the ^ezc7 root; constant in a1prime
                entireRHS(isnan(entireRHS))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                temp5=~(entireRHS==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                entireRHS(temp5)=entireRHS(temp5).^ezc7(N_j);  % matlab otherwise puts 0 to negative power to infinity
            else
                % Modify the Return Function appropriately for Epstein-Zin Preferences
                becareful=isfinite(ReturnMatrix_d4); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                ReturnMatrix_d4(becareful)=(ezc1*ReturnMatrix_d4(becareful).^ezc2(N_j)).^ezc7(N_j);
                entireRHS=ReturnMatrix_d4+WGcol_d13; % warm-glow (zero if not using); constant in a1prime
            end
            [~,maxindex_d4]=max(entireRHS,[],2);

            midpoint_d4=max(min(maxindex_d4,n_a1(1)-1),2);
            a1primeindexesfine=(midpoint_d4+(midpoint_d4-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,n_bothz,n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2,0);
            if warmglow==1
                becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                temp2_ii=ReturnMatrix_ii;
                temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(N_j);
                entireRHS_ii=reshape(ezc1*reshape(temp2_ii,[N_d13,n2long,N_a1,N_a2,N_bothz,N_e])+DiscountedWGcol_d13,[N_d13*n2long,N_a1*N_a2,N_bothz,N_e]);
                entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(N_j);
            else
                becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                ReturnMatrix_ii(becareful)=(ezc1*ReturnMatrix_ii(becareful).^ezc2(N_j)).^ezc7(N_j);
                entireRHS_ii=reshape(reshape(ReturnMatrix_ii,[N_d13,n2long,N_a1,N_a2,N_bothz,N_e])+WGcol_d13,[N_d13*n2long,N_a1*N_a2,N_bothz,N_e]);
            end
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            V_ford4_jj(:,:,:,d4_c)=shiftdim(Vtempii,1);
            d_ind=rem(maxindexL2-1,N_d13)+1;
            allind=d_ind+N_d13*aind+N_d13*N_a*zeindB;
            mid_at=shiftdim(squeeze(midpoint_d4(allind)),-1);
            L2offset=ceil(maxindexL2/N_d13);
            linidx_lower  = d_ind                    + N_d13*n2long*aind + N_d13*n2long*N_a*zeindB;
            linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind + N_d13*n2long*N_a*zeindB;
            if warmglow==1
                isInfLower    = (temp2_ii(linidx_lower) == -Inf);
                isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
            else
                isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
                isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
            end
            inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
            inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
            flag_ford4_jj(:,:,:,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

            Policy_ford4_jj(:,:,:,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
            % d2 at j=N_j
            if warmglow==1
                d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1; % [1,N_a,N_bothz,N_e]
                d2index_ford4_jj(:,:,:,d4_c)=shiftdim(d2index(d3opt),1); % d2 comes from refining the warm-glow (no a nor bothz nor e in WGmatrix)
            else
                d2index_ford4_jj(:,:,:,d4_c)=1; % d2 meaningless at j=N_j without warm-glow
            end
        end
    elseif vfoptions.lowmemory==1
        for d4_c=1:N_d4
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_d4e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,n_bothz,special_n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1,0);
                if warmglow==1
                    % Modify the Return Function appropriately for Epstein-Zin Preferences (pre-root; the warm-glow enters INSIDE the ^ezc7 root)
                    becareful=isfinite(ReturnMatrix_d4e); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    temp2=ReturnMatrix_d4e;
                    temp2(becareful)=ReturnMatrix_d4e(becareful).^ezc2(N_j);
                    entireRHS_e=ezc1*temp2+DiscountedWGcol_d13; % warm-glow composed INSIDE the ^ezc7 root; constant in a1prime
                    entireRHS_e(isnan(entireRHS_e))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                    temp5=~(entireRHS_e==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                    entireRHS_e(temp5)=entireRHS_e(temp5).^ezc7(N_j);  % matlab otherwise puts 0 to negative power to infinity
                else
                    % Modify the Return Function appropriately for Epstein-Zin Preferences
                    becareful=isfinite(ReturnMatrix_d4e); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    ReturnMatrix_d4e(becareful)=(ezc1*ReturnMatrix_d4e(becareful).^ezc2(N_j)).^ezc7(N_j);
                    entireRHS_e=ReturnMatrix_d4e+WGcol_d13; % warm-glow (zero if not using); constant in a1prime
                end
                [~,maxindex_d4e]=max(entireRHS_e,[],2);

                midpoint_d4e=max(min(maxindex_d4e,n_a1(1)-1),2);
                a1primeindexesfine=(midpoint_d4e+(midpoint_d4e-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,n_bothz,special_n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,2,0);
                if warmglow==1
                    becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    temp2_ii=ReturnMatrix_ii;
                    temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(N_j);
                    entireRHS_ii=reshape(ezc1*reshape(temp2_ii,[N_d13,n2long,N_a1,N_a2,N_bothz])+DiscountedWGcol_d13,[N_d13*n2long,N_a1*N_a2,N_bothz]);
                    entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                    temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                    entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(N_j);
                else
                    becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    ReturnMatrix_ii(becareful)=(ezc1*ReturnMatrix_ii(becareful).^ezc2(N_j)).^ezc7(N_j);
                    entireRHS_ii=reshape(reshape(ReturnMatrix_ii,[N_d13,n2long,N_a1,N_a2,N_bothz])+WGcol_d13,[N_d13*n2long,N_a1*N_a2,N_bothz]);
                end
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                V_ford4_jj(:,:,e_c,d4_c)=shiftdim(Vtempii,1);
                d_ind=rem(maxindexL2-1,N_d13)+1;
                allind=d_ind+N_d13*aind+N_d13*N_a*zindB;
                mid_at=shiftdim(squeeze(midpoint_d4e(allind)),-1);
                L2offset=ceil(maxindexL2/N_d13);
                linidx_lower  = d_ind                    + N_d13*n2long*aind + N_d13*n2long*N_a*zindB;
                linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind + N_d13*n2long*N_a*zindB;
                if warmglow==1
                    isInfLower    = (temp2_ii(linidx_lower) == -Inf);
                    isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
                else
                    isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
                    isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
                end
                inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                flag_ford4_jj(:,:,e_c,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

                Policy_ford4_jj(:,:,e_c,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
                % d2 at j=N_j
                if warmglow==1
                    d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1; % [1,N_a,N_bothz]
                    d2index_ford4_jj(:,:,e_c,d4_c)=shiftdim(d2index(d3opt),1); % d2 comes from refining the warm-glow (no a nor bothz nor e in WGmatrix)
                else
                    d2index_ford4_jj(:,:,e_c,d4_c)=1; % d2 meaningless at j=N_j without warm-glow
                end
            end
        end
    elseif vfoptions.lowmemory==2
        for d4_c=1:N_d4
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];
            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,N_j);
                semizBind=shiftdim(gpuArray(0:1:N_semiz-1),-1);
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d4e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,[n_semiz,ones(1,length(n_z))],special_n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, z_valblock, e_val, ReturnFnParamsCell,1,0);
                    if warmglow==1
                        % Modify the Return Function appropriately for Epstein-Zin Preferences (pre-root; the warm-glow enters INSIDE the ^ezc7 root)
                        becareful=isfinite(ReturnMatrix_d4e); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                        temp2=ReturnMatrix_d4e;
                        temp2(becareful)=ReturnMatrix_d4e(becareful).^ezc2(N_j);
                        entireRHS_e=ezc1*temp2+DiscountedWGcol_d13; % warm-glow composed INSIDE the ^ezc7 root; constant in a1prime
                        entireRHS_e(isnan(entireRHS_e))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                        temp5=~(entireRHS_e==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                        entireRHS_e(temp5)=entireRHS_e(temp5).^ezc7(N_j);  % matlab otherwise puts 0 to negative power to infinity
                    else
                        % Modify the Return Function appropriately for Epstein-Zin Preferences
                        becareful=isfinite(ReturnMatrix_d4e); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                        ReturnMatrix_d4e(becareful)=(ezc1*ReturnMatrix_d4e(becareful).^ezc2(N_j)).^ezc7(N_j);
                        entireRHS_e=ReturnMatrix_d4e+WGcol_d13; % warm-glow (zero if not using); constant in a1prime
                    end
                    [~,maxindex_d4e]=max(entireRHS_e,[],2);

                    midpoint_d4e=max(min(maxindex_d4e,n_a1(1)-1),2);
                    a1primeindexesfine=(midpoint_d4e+(midpoint_d4e-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,[n_semiz,ones(1,length(n_z))],special_n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, z_valblock, e_val, ReturnFnParamsCell,2,0);
                    if warmglow==1
                        becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                        temp2_ii=ReturnMatrix_ii;
                        temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(N_j);
                        entireRHS_ii=reshape(ezc1*reshape(temp2_ii,[N_d13,n2long,N_a1,N_a2,N_semiz])+DiscountedWGcol_d13,[N_d13*n2long,N_a1*N_a2,N_semiz]);
                        entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                        temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                        entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(N_j);
                    else
                        becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                        ReturnMatrix_ii(becareful)=(ezc1*ReturnMatrix_ii(becareful).^ezc2(N_j)).^ezc7(N_j);
                        entireRHS_ii=reshape(reshape(ReturnMatrix_ii,[N_d13,n2long,N_a1,N_a2,N_semiz])+WGcol_d13,[N_d13*n2long,N_a1*N_a2,N_semiz]);
                    end
                    [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                    V_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(Vtempii,1);
                    d_ind=rem(maxindexL2-1,N_d13)+1;
                    allind=d_ind+N_d13*aind+N_d13*N_a*semizBind;
                    mid_at=shiftdim(squeeze(midpoint_d4e(allind)),-1);
                    L2offset=ceil(maxindexL2/N_d13);
                    linidx_lower  = d_ind                    + N_d13*n2long*aind + N_d13*n2long*N_a*semizBind;
                    linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind + N_d13*n2long*N_a*semizBind;
                    if warmglow==1
                        isInfLower    = (temp2_ii(linidx_lower) == -Inf);
                        isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
                    else
                        isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
                        isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
                    end
                    inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                    inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                    flag_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

                    Policy_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
                    % d2 at j=N_j
                    if warmglow==1
                        d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1; % [1,N_a,N_semiz]
                        d2index_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(d2index(d3opt),1); % d2 comes from refining the warm-glow
                    else
                        d2index_ford4_jj(:,semizblock,e_c,d4_c)=1; % d2 meaningless at j=N_j without warm-glow
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==3
        for d4_c=1:N_d4
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];
            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,special_n_bothz,special_n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0);
                    if warmglow==1
                        % Modify the Return Function appropriately for Epstein-Zin Preferences (pre-root; the warm-glow enters INSIDE the ^ezc7 root)
                        becareful=isfinite(ReturnMatrix_ze); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                        temp2=ReturnMatrix_ze;
                        temp2(becareful)=ReturnMatrix_ze(becareful).^ezc2(N_j);
                        entireRHS_ze=ezc1*temp2+DiscountedWGcol_d13; % warm-glow composed INSIDE the ^ezc7 root; constant in a1prime
                        entireRHS_ze(isnan(entireRHS_ze))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                        temp5=~(entireRHS_ze==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                        entireRHS_ze(temp5)=entireRHS_ze(temp5).^ezc7(N_j);  % matlab otherwise puts 0 to negative power to infinity
                    else
                        % Modify the Return Function appropriately for Epstein-Zin Preferences
                        becareful=isfinite(ReturnMatrix_ze); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                        ReturnMatrix_ze(becareful)=(ezc1*ReturnMatrix_ze(becareful).^ezc2(N_j)).^ezc7(N_j);
                        entireRHS_ze=ReturnMatrix_ze+WGcol_d13; % warm-glow (zero if not using); constant in a1prime
                    end
                    [~,maxindex_ze]=max(entireRHS_ze,[],2);

                    midpoint_ze=max(min(maxindex_ze,n_a1(1)-1),2);
                    a1primeindexesfine=(midpoint_ze+(midpoint_ze-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,special_n_bothz,special_n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, z_val, e_val, ReturnFnParamsCell,2,0);
                    if warmglow==1
                        becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                        temp2_ii=ReturnMatrix_ii;
                        temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(N_j);
                        entireRHS_ii=reshape(ezc1*reshape(temp2_ii,[N_d13,n2long,N_a1,N_a2])+DiscountedWGcol_d13,[N_d13*n2long,N_a1*N_a2]);
                        entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                        temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                        entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(N_j);
                    else
                        becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                        ReturnMatrix_ii(becareful)=(ezc1*ReturnMatrix_ii(becareful).^ezc2(N_j)).^ezc7(N_j);
                        entireRHS_ii=reshape(reshape(ReturnMatrix_ii,[N_d13,n2long,N_a1,N_a2])+WGcol_d13,[N_d13*n2long,N_a1*N_a2]);
                    end
                    [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                    V_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(Vtempii,1);
                    d_ind=rem(maxindexL2-1,N_d13)+1;
                    allind=d_ind+N_d13*aind;
                    mid_at=midpoint_ze(allind);
                    L2offset=ceil(maxindexL2/N_d13);
                    linidx_lower  = d_ind                    + N_d13*n2long*aind;
                    linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind;
                    if warmglow==1
                        isInfLower    = (temp2_ii(linidx_lower) == -Inf);
                        isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
                    else
                        isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
                        isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
                    end
                    inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                    inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                    flag_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

                    Policy_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
                    % d2 at j=N_j
                    if warmglow==1
                        d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1; % [1,N_a]
                        d2index_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(d2index(d3opt),1); % d2 comes from refining the warm-glow
                    else
                        d2index_ford4_jj(:,z_c,e_c,d4_c)=1; % d2 meaningless at j=N_j without warm-glow
                    end
                end
            end
        end
    end
    % combine across d4 (inlined)
    [Vbest,d4winner]=max(V_ford4_jj,[],4);
    V(:,:,:,N_j)=Vbest;
    Ncomb=N_a*N_bothz*N_e;
    linidx=(1:1:Ncomb)'+Ncomb*(reshape(d4winner,[Ncomb,1])-1);
    polenc=reshape(Policy_ford4_jj(linidx),[N_a,N_bothz,N_e]);
    d2winner=reshape(d2index_ford4_jj(linidx),[N_a,N_bothz,N_e]);
    flagwinner=reshape(flag_ford4_jj(linidx),[N_a,N_bothz,N_e]);
    d13part=rem(polenc-1,N_d13)+1;
    tmp=ceil(polenc/N_d13);
    midpart=rem(tmp-1,N_a1)+1;
    L2offset=ceil(tmp/N_a1);
    adjust=(L2offset<1+n2short+1);
    a1prime_low=midpart-adjust;
    L2ind=L2offset-(n2short+1)*(~adjust);
    d1part=rem(d13part-1,N_d1)+1;
    d3part=rem(ceil(d13part/N_d1)-1,N_d3)+1;
    Policy(1,:,:,:,N_j)=reshape(d1part,[1,N_a,N_bothz,N_e]);
    Policy(2,:,:,:,N_j)=reshape(d2winner,[1,N_a,N_bothz,N_e]);
    Policy(3,:,:,:,N_j)=reshape(d3part,[1,N_a,N_bothz,N_e]);
    Policy(4,:,:,:,N_j)=reshape(d4winner,[1,N_a,N_bothz,N_e]);
    Policy(5,:,:,:,N_j)=reshape(a1prime_low,[1,N_a,N_bothz,N_e]);
    Policy(6,:,:,:,N_j)=reshape(L2ind,[1,N_a,N_bothz,N_e]);
    Policy(7,:,:,:,N_j)=reshape(flagwinner,[1,N_a,N_bothz,N_e]);
else
    if warmglow==0 % if warmglow==1 these were already created above
        aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,N_j);
        [a2primeIndex,a2primeProbs]=CreateRiskyAssetFnMatrix(aprimeFn, n_d23, n_a2, n_u, d23_grid, a2_grid, u_grid, aprimeFnParamsVec,2);
    end

    V_Jplus1=reshape(vfoptions.V_Jplus1,[N_a,N_bothz,N_e]);

    % Part of Epstein-Zin is before taking expectation
    temp=V_Jplus1;
    temp(isfinite(V_Jplus1))=(ezc4*V_Jplus1(isfinite(V_Jplus1))).^ezc5(N_j);
    temp(V_Jplus1==-Inf)=-Inf*ezc4; % a -Inf (dead) continuation must stay infinitely bad: with ezc4=-1 the untouched -Inf would come out of ezc3*beta*(.) as +Inf

    % Expectation over eprime (on the transformed object)
    EVnext=sum(temp.*shiftdim(pi_e_J(:,N_j+1),-2),3); % [N_a,N_bothz]

    if isstruct(pi_semiz_J)
        pi_semiz=gpuArray(reshape(full(pi_semiz_J.(['j',num2str(N_j)])),[N_semiz,N_semiz,N_d4]));
    else
        pi_semiz=pi_semiz_J(:,:,:,N_j);
    end

    bothz_gridvals=bothz_gridvals_J(:,:,N_j);
    e_gridvals=e_gridvals_J(:,:,N_j);
    pi_z=pi_z_J(:,:,N_j);

    %% per-period inner with e (inlined; e already integrated out of EVnext)
    aprimeIndex=repelem((1:1:N_a1)',N_d23,N_u)+N_a1*repmat(a2primeIndex-1,N_a1,1);
    aprimeplus1Index=repelem((1:1:N_a1)',N_d23,N_u)+N_a1*repmat(a2primeIndex,N_a1,1);

    if vfoptions.lowmemory==0
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z, pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            % Expectation over bothz' (on the transformed object)
            EVinf=(EVnext==-Inf); EVpinf=(EVnext==Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; EV(EVpinf)=1e250; EV(isnan(EV))=0; % stop +-Inf*0 -> NaN inside the product; a NaN entry contributes zero, as in the broadcast
            EV=EV*pi_bothz';
            EVinf=(EVinf*(pi_bothz'>0)>0); EVpinf=(EVpinf*(pi_bothz'>0)>0);
            EV(EVinf)=-Inf; EV(EVpinf)=Inf; EV(EVinf&EVpinf)=NaN; % exact +-Inf restoration; Inf-Inf is NaN, as in the broadcast sum
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            % u-lottery on the transformed object
            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u',2)+sum(EV2.*pi_u',2);
            EV=reshape(EV,[N_d23,N_a1,N_bothz]);

            % Interpolate the transformed EV over a1prime (BEFORE the certainty-equivalent power ^ezc6)
            EVinterp=permute(interp1(a1_gridvals,permute(EV,[2,1,3]),a1prime_grid),[2,1,3]); % [N_d23,N_a1prime,N_bothz]

            % Certainty-equivalent (and mortality-risk/warm-glow) transform, pointwise
            temp4=EV;
            temp4interp=EVinterp;
            if warmglow==1
                WGmatrixbig=WGmatrix.*ones(1,N_a1,N_bothz);
                becareful=logical((~(temp4==-Inf)).*isfinite(WGmatrixbig)); % both are finite
                temp4(becareful)=(sj(N_j)*temp4(becareful).^ezc8(N_j)+(1-sj(N_j))*WGmatrixbig(becareful).^ezc8(N_j)).^ezc6(N_j);
                temp4((EV==0)&(WGmatrixbig==0))=0; % Is actually zero
                WGmatrixbigfine=WGmatrix.*ones(1,N_a1prime,N_bothz);
                becareful=logical((~(temp4interp==-Inf)).*isfinite(WGmatrixbigfine)); % both are finite
                temp4interp(becareful)=(sj(N_j)*temp4interp(becareful).^ezc8(N_j)+(1-sj(N_j))*WGmatrixbigfine(becareful).^ezc8(N_j)).^ezc6(N_j);
                temp4interp((EVinterp==0)&(WGmatrixbigfine==0))=0; % Is actually zero
            else % not using warmglow
                temp4(~(temp4==-Inf))=(sj(N_j)*temp4(~(temp4==-Inf)).^ezc8(N_j)).^ezc6(N_j);
                temp4(EV==0)=0;
                temp4interp(~(temp4interp==-Inf))=(sj(N_j)*temp4interp(~(temp4interp==-Inf)).^ezc8(N_j)).^ezc6(N_j);
                temp4interp(EVinterp==0)=0;
            end

            % Refine d2 out of the continuation (ezc9 handles the sign so the max is correct), coarse and fine
            temp4_onlyd3=max(ezc9*ezc3*reshape((~isinf(temp4)).*temp4,[N_d2,N_d3*N_a1,N_bothz]),[],1);
            [temp4interp_onlyd3,d2indexfine]=max(ezc9*ezc3*reshape((~isinf(temp4interp)).*temp4interp,[N_d2,N_d3*N_a1prime,N_bothz]),[],1);
            d2indexfine_resh=reshape(d2indexfine,[N_d3,N_a1prime,N_bothz]);

            % DiscountedEV (the ezc9 outside undoes the sign flip used inside the refine)
            DiscountedEV=DiscountFactorParamsVec*ezc9*reshape(temp4_onlyd3,[N_d3,N_a1,1,1,N_bothz]);
            DiscountedEVinterp=DiscountFactorParamsVec*ezc9*reshape(temp4interp_onlyd3,[N_d3,N_a1prime,1,1,N_bothz]);
            DiscountedEV_d13=repelem(DiscountedEV,N_d1,1);
            DiscountedEVinterp_d13=repelem(DiscountedEVinterp,N_d1,1);

            % Level-1 Return at coarse a1prime grid
            ReturnMatrix_d4=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,n_bothz,n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals, e_gridvals, ReturnFnParamsCell,1,0);
            % Modify the Return Function appropriately for Epstein-Zin Preferences
            becareful=isfinite(ReturnMatrix_d4); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
            temp2=ReturnMatrix_d4;
            temp2(becareful)=ReturnMatrix_d4(becareful).^ezc2(N_j);
            entireRHS=ezc1*temp2+DiscountedEV_d13; % broadcast a2,e
            entireRHS(isnan(entireRHS))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
            temp5=~(entireRHS==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
            entireRHS(temp5)=entireRHS(temp5).^ezc7(N_j);  % matlab otherwise puts 0 to negative power to infinity

            [~,maxindex]=max(entireRHS,[],2);

            midpoint=max(min(maxindex,n_a1(1)-1),2);
            a1primeindexesfine=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,n_bothz,n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, bothz_gridvals, e_gridvals, ReturnFnParamsCell,2,0);
            becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
            temp2_ii=ReturnMatrix_ii;
            temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(N_j);
            da1primez=(1:1:N_d13)'+N_d13*(a1primeindexesfine-1)+N_d13*N_a1prime*zind;
            entireRHS_ii=ezc1*temp2_ii+reshape(DiscountedEVinterp_d13(da1primez(:)),[N_d13*n2long,N_a1*N_a2,N_bothz,N_e]);
            entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
            temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
            entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(N_j);
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            V_ford4_jj(:,:,:,d4_c)=shiftdim(Vtempii,1);
            d_ind=rem(maxindexL2-1,N_d13)+1;
            allind=d_ind+N_d13*aind+N_d13*N_a*zeindB;
            mid_at=shiftdim(squeeze(midpoint(allind)),-1);
            L2offset=ceil(maxindexL2/N_d13);
            linidx_lower  = d_ind                    + N_d13*n2long*aind + N_d13*n2long*N_a*zeindB;
            linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind + N_d13*n2long*N_a*zeindB;
            isInfLower    = (temp2_ii(linidx_lower) == -Inf);
            isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
            inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
            inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
            flag_ford4_jj(:,:,:,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

            Policy_ford4_jj(:,:,:,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
            % d2 lookup — read off the FINE refine at the chosen fine a1prime point (d2indexfine_resh depends on (d3,a1prime,bothz) — not e)
            d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1; % [1,N_a,N_bothz,N_e]
            a1mid=midpoint(allind); % [1,N_a,N_bothz,N_e]
            a1fine=(a1mid+(a1mid-1)*n2short)+L2offset-n2short-2; % chosen fine a1prime index
            zlin=shiftdim(gpuArray(0:N_bothz-1),-1); % [1,1,N_bothz]
            linlookup=d3opt+N_d3*(a1fine-1)+N_d3*N_a1prime*zlin; % broadcasts to [1,N_a,N_bothz,N_e]
            d2index_ford4_jj(:,:,:,d4_c)=shiftdim(d2indexfine_resh(linlookup),1);
        end

    elseif vfoptions.lowmemory==1
        special_n_e=ones(1,length(n_e));
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z, pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            % Expectation over bothz' (on the transformed object)
            EVinf=(EVnext==-Inf); EVpinf=(EVnext==Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; EV(EVpinf)=1e250; EV(isnan(EV))=0; % stop +-Inf*0 -> NaN inside the product; a NaN entry contributes zero, as in the broadcast
            EV=EV*pi_bothz';
            EVinf=(EVinf*(pi_bothz'>0)>0); EVpinf=(EVpinf*(pi_bothz'>0)>0);
            EV(EVinf)=-Inf; EV(EVpinf)=Inf; EV(EVinf&EVpinf)=NaN; % exact +-Inf restoration; Inf-Inf is NaN, as in the broadcast sum
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            % u-lottery on the transformed object
            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u',2)+sum(EV2.*pi_u',2);
            EV=reshape(EV,[N_d23,N_a1,N_bothz]);

            % Interpolate the transformed EV over a1prime (BEFORE the certainty-equivalent power ^ezc6)
            EVinterp=permute(interp1(a1_gridvals,permute(EV,[2,1,3]),a1prime_grid),[2,1,3]); % [N_d23,N_a1prime,N_bothz]

            % Certainty-equivalent (and mortality-risk/warm-glow) transform, pointwise
            temp4=EV;
            temp4interp=EVinterp;
            if warmglow==1
                WGmatrixbig=WGmatrix.*ones(1,N_a1,N_bothz);
                becareful=logical((~(temp4==-Inf)).*isfinite(WGmatrixbig)); % both are finite
                temp4(becareful)=(sj(N_j)*temp4(becareful).^ezc8(N_j)+(1-sj(N_j))*WGmatrixbig(becareful).^ezc8(N_j)).^ezc6(N_j);
                temp4((EV==0)&(WGmatrixbig==0))=0; % Is actually zero
                WGmatrixbigfine=WGmatrix.*ones(1,N_a1prime,N_bothz);
                becareful=logical((~(temp4interp==-Inf)).*isfinite(WGmatrixbigfine)); % both are finite
                temp4interp(becareful)=(sj(N_j)*temp4interp(becareful).^ezc8(N_j)+(1-sj(N_j))*WGmatrixbigfine(becareful).^ezc8(N_j)).^ezc6(N_j);
                temp4interp((EVinterp==0)&(WGmatrixbigfine==0))=0; % Is actually zero
            else % not using warmglow
                temp4(~(temp4==-Inf))=(sj(N_j)*temp4(~(temp4==-Inf)).^ezc8(N_j)).^ezc6(N_j);
                temp4(EV==0)=0;
                temp4interp(~(temp4interp==-Inf))=(sj(N_j)*temp4interp(~(temp4interp==-Inf)).^ezc8(N_j)).^ezc6(N_j);
                temp4interp(EVinterp==0)=0;
            end

            % Refine d2 out of the continuation (ezc9 handles the sign so the max is correct), coarse and fine
            temp4_onlyd3=max(ezc9*ezc3*reshape((~isinf(temp4)).*temp4,[N_d2,N_d3*N_a1,N_bothz]),[],1);
            [temp4interp_onlyd3,d2indexfine]=max(ezc9*ezc3*reshape((~isinf(temp4interp)).*temp4interp,[N_d2,N_d3*N_a1prime,N_bothz]),[],1);
            d2indexfine_resh=reshape(d2indexfine,[N_d3,N_a1prime,N_bothz]);

            % DiscountedEV (the ezc9 outside undoes the sign flip used inside the refine)
            DiscountedEV=DiscountFactorParamsVec*ezc9*reshape(temp4_onlyd3,[N_d3,N_a1,1,1,N_bothz]);
            DiscountedEVinterp=DiscountFactorParamsVec*ezc9*reshape(temp4interp_onlyd3,[N_d3,N_a1prime,1,1,N_bothz]);
            DiscountedEV_d13=repelem(DiscountedEV,N_d1,1);
            DiscountedEVinterp_d13=repelem(DiscountedEVinterp,N_d1,1);

            for e_c=1:N_e
                e_val=e_gridvals(e_c,:);
                ReturnMatrix_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,n_bothz,special_n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals, e_val, ReturnFnParamsCell,1,0);
                % Modify the Return Function appropriately for Epstein-Zin Preferences
                becareful=isfinite(ReturnMatrix_e); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                temp2=ReturnMatrix_e;
                temp2(becareful)=ReturnMatrix_e(becareful).^ezc2(N_j);
                entireRHS_e=ezc1*temp2+DiscountedEV_d13;
                entireRHS_e(isnan(entireRHS_e))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                temp5=~(entireRHS_e==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                entireRHS_e(temp5)=entireRHS_e(temp5).^ezc7(N_j);  % matlab otherwise puts 0 to negative power to infinity
                [~,maxindex]=max(entireRHS_e,[],2);

                midpoint=max(min(maxindex,n_a1(1)-1),2);
                a1primeindexesfine=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,n_bothz,special_n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, bothz_gridvals, e_val, ReturnFnParamsCell,2,0);
                becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                temp2_ii=ReturnMatrix_ii;
                temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(N_j);
                da1primez=(1:1:N_d13)'+N_d13*(a1primeindexesfine-1)+N_d13*N_a1prime*zind;
                entireRHS_ii=ezc1*temp2_ii+reshape(DiscountedEVinterp_d13(da1primez(:)),[N_d13*n2long,N_a1*N_a2,N_bothz]);
                entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(N_j);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                V_ford4_jj(:,:,e_c,d4_c)=shiftdim(Vtempii,1);
                d_ind=rem(maxindexL2-1,N_d13)+1;
                allind=d_ind+N_d13*aind+N_d13*N_a*zindB;
                mid_at=shiftdim(squeeze(midpoint(allind)),-1);
                L2offset=ceil(maxindexL2/N_d13);
                linidx_lower  = d_ind                    + N_d13*n2long*aind + N_d13*n2long*N_a*zindB;
                linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind + N_d13*n2long*N_a*zindB;
                isInfLower    = (temp2_ii(linidx_lower) == -Inf);
                isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
                inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                flag_ford4_jj(:,:,e_c,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

                Policy_ford4_jj(:,:,e_c,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
                % d2 lookup — read off the FINE refine at the chosen fine a1prime point
                d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1; % [1,N_a,N_bothz]
                a1mid=midpoint(allind);
                a1fine=(a1mid+(a1mid-1)*n2short)+L2offset-n2short-2; % chosen fine a1prime index
                zlin=shiftdim(gpuArray(0:N_bothz-1),-1);
                linlookup=d3opt+N_d3*(a1fine-1)+N_d3*N_a1prime*zlin;
                d2index_ford4_jj(:,:,e_c,d4_c)=shiftdim(d2indexfine_resh(linlookup),1);
            end
        end

    elseif vfoptions.lowmemory==2
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z, pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            % Expectation over bothz' (on the transformed object)
            EVinf=(EVnext==-Inf); EVpinf=(EVnext==Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; EV(EVpinf)=1e250; EV(isnan(EV))=0; % stop +-Inf*0 -> NaN inside the product; a NaN entry contributes zero, as in the broadcast
            EV=EV*pi_bothz';
            EVinf=(EVinf*(pi_bothz'>0)>0); EVpinf=(EVpinf*(pi_bothz'>0)>0);
            EV(EVinf)=-Inf; EV(EVpinf)=Inf; EV(EVinf&EVpinf)=NaN; % exact +-Inf restoration; Inf-Inf is NaN, as in the broadcast sum
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            % u-lottery on the transformed object
            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u',2)+sum(EV2.*pi_u',2);
            EV=reshape(EV,[N_d23,N_a1,N_bothz]);

            % Interpolate the transformed EV over a1prime (BEFORE the certainty-equivalent power ^ezc6)
            EVinterp=permute(interp1(a1_gridvals,permute(EV,[2,1,3]),a1prime_grid),[2,1,3]); % [N_d23,N_a1prime,N_bothz]

            % Certainty-equivalent (and mortality-risk/warm-glow) transform, pointwise
            temp4=EV;
            temp4interp=EVinterp;
            if warmglow==1
                WGmatrixbig=WGmatrix.*ones(1,N_a1,N_bothz);
                becareful=logical((~(temp4==-Inf)).*isfinite(WGmatrixbig)); % both are finite
                temp4(becareful)=(sj(N_j)*temp4(becareful).^ezc8(N_j)+(1-sj(N_j))*WGmatrixbig(becareful).^ezc8(N_j)).^ezc6(N_j);
                temp4((EV==0)&(WGmatrixbig==0))=0; % Is actually zero
                WGmatrixbigfine=WGmatrix.*ones(1,N_a1prime,N_bothz);
                becareful=logical((~(temp4interp==-Inf)).*isfinite(WGmatrixbigfine)); % both are finite
                temp4interp(becareful)=(sj(N_j)*temp4interp(becareful).^ezc8(N_j)+(1-sj(N_j))*WGmatrixbigfine(becareful).^ezc8(N_j)).^ezc6(N_j);
                temp4interp((EVinterp==0)&(WGmatrixbigfine==0))=0; % Is actually zero
            else % not using warmglow
                temp4(~(temp4==-Inf))=(sj(N_j)*temp4(~(temp4==-Inf)).^ezc8(N_j)).^ezc6(N_j);
                temp4(EV==0)=0;
                temp4interp(~(temp4interp==-Inf))=(sj(N_j)*temp4interp(~(temp4interp==-Inf)).^ezc8(N_j)).^ezc6(N_j);
                temp4interp(EVinterp==0)=0;
            end

            % Refine d2 out of the continuation (ezc9 handles the sign so the max is correct), coarse and fine
            temp4_onlyd3=max(ezc9*ezc3*reshape((~isinf(temp4)).*temp4,[N_d2,N_d3*N_a1,N_bothz]),[],1);
            [temp4interp_onlyd3,d2indexfine]=max(ezc9*ezc3*reshape((~isinf(temp4interp)).*temp4interp,[N_d2,N_d3*N_a1prime,N_bothz]),[],1);
            d2indexfine_resh=reshape(d2indexfine,[N_d3,N_a1prime,N_bothz]);

            % DiscountedEV (the ezc9 outside undoes the sign flip used inside the refine)
            DiscountedEV=DiscountFactorParamsVec*ezc9*reshape(temp4_onlyd3,[N_d3,N_a1,1,1,N_bothz]);
            DiscountedEVinterp=DiscountFactorParamsVec*ezc9*reshape(temp4interp_onlyd3,[N_d3,N_a1prime,1,1,N_bothz]);

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals(semizblock,:);
                semizind=shiftdim(gpuArray(0:1:N_semiz-1),-3);
                semizBind=shiftdim(gpuArray(0:1:N_semiz-1),-1);
                DiscountedEVblock=DiscountedEV(:,:,:,:,semizblock);
                DiscountedEVblock_d13=repelem(DiscountedEVblock,N_d1,1);
                DiscountedEVinterpblock=DiscountedEVinterp(:,:,:,:,semizblock);
                DiscountedEVinterpblock_d13=repelem(DiscountedEVinterpblock,N_d1,1);
                d2indexfine_reshblock=d2indexfine_resh(:,:,semizblock);
                for e_c=1:N_e
                    e_val=e_gridvals(e_c,:);
                    ReturnMatrix_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,[n_semiz,ones(1,length(n_z))],special_n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, z_valblock, e_val, ReturnFnParamsCell,1,0);
                    % Modify the Return Function appropriately for Epstein-Zin Preferences
                    becareful=isfinite(ReturnMatrix_e); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    temp2=ReturnMatrix_e;
                    temp2(becareful)=ReturnMatrix_e(becareful).^ezc2(N_j);
                    entireRHS_e=ezc1*temp2+DiscountedEVblock_d13;
                    entireRHS_e(isnan(entireRHS_e))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                    temp5=~(entireRHS_e==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                    entireRHS_e(temp5)=entireRHS_e(temp5).^ezc7(N_j);  % matlab otherwise puts 0 to negative power to infinity
                    [~,maxindex]=max(entireRHS_e,[],2);

                    midpoint=max(min(maxindex,n_a1(1)-1),2);
                    a1primeindexesfine=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,[n_semiz,ones(1,length(n_z))],special_n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, z_valblock, e_val, ReturnFnParamsCell,2,0);
                    becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    temp2_ii=ReturnMatrix_ii;
                    temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(N_j);
                    da1primez=(1:1:N_d13)'+N_d13*(a1primeindexesfine-1)+N_d13*N_a1prime*semizind;
                    entireRHS_ii=ezc1*temp2_ii+reshape(DiscountedEVinterpblock_d13(da1primez(:)),[N_d13*n2long,N_a1*N_a2,N_semiz]);
                    entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                    temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                    entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(N_j);
                    [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                    V_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(Vtempii,1);
                    d_ind=rem(maxindexL2-1,N_d13)+1;
                    allind=d_ind+N_d13*aind+N_d13*N_a*semizBind;
                    mid_at=shiftdim(squeeze(midpoint(allind)),-1);
                    L2offset=ceil(maxindexL2/N_d13);
                    linidx_lower  = d_ind                    + N_d13*n2long*aind + N_d13*n2long*N_a*semizBind;
                    linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind + N_d13*n2long*N_a*semizBind;
                    isInfLower    = (temp2_ii(linidx_lower) == -Inf);
                    isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
                    inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                    inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                    flag_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

                    Policy_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
                    % d2 lookup — read off the FINE refine at the chosen fine a1prime point
                    d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1;
                    a1mid=midpoint(allind);
                    a1fine=(a1mid+(a1mid-1)*n2short)+L2offset-n2short-2; % chosen fine a1prime index
                    zlin=shiftdim(gpuArray(0:N_semiz-1),-1);
                    linlookup=d3opt+N_d3*(a1fine-1)+N_d3*N_a1prime*zlin;
                    d2index_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(d2indexfine_reshblock(linlookup),1);
                end
            end
        end

    elseif vfoptions.lowmemory==3
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z, pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            % Expectation over bothz' (on the transformed object)
            EVinf=(EVnext==-Inf); EVpinf=(EVnext==Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; EV(EVpinf)=1e250; EV(isnan(EV))=0; % stop +-Inf*0 -> NaN inside the product; a NaN entry contributes zero, as in the broadcast
            EV=EV*pi_bothz';
            EVinf=(EVinf*(pi_bothz'>0)>0); EVpinf=(EVpinf*(pi_bothz'>0)>0);
            EV(EVinf)=-Inf; EV(EVpinf)=Inf; EV(EVinf&EVpinf)=NaN; % exact +-Inf restoration; Inf-Inf is NaN, as in the broadcast sum
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            % u-lottery on the transformed object
            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u',2)+sum(EV2.*pi_u',2);
            EV=reshape(EV,[N_d23,N_a1,N_bothz]);

            % Interpolate the transformed EV over a1prime (BEFORE the certainty-equivalent power ^ezc6)
            EVinterp=permute(interp1(a1_gridvals,permute(EV,[2,1,3]),a1prime_grid),[2,1,3]); % [N_d23,N_a1prime,N_bothz]

            % Certainty-equivalent (and mortality-risk/warm-glow) transform, pointwise
            temp4=EV;
            temp4interp=EVinterp;
            if warmglow==1
                WGmatrixbig=WGmatrix.*ones(1,N_a1,N_bothz);
                becareful=logical((~(temp4==-Inf)).*isfinite(WGmatrixbig)); % both are finite
                temp4(becareful)=(sj(N_j)*temp4(becareful).^ezc8(N_j)+(1-sj(N_j))*WGmatrixbig(becareful).^ezc8(N_j)).^ezc6(N_j);
                temp4((EV==0)&(WGmatrixbig==0))=0; % Is actually zero
                WGmatrixbigfine=WGmatrix.*ones(1,N_a1prime,N_bothz);
                becareful=logical((~(temp4interp==-Inf)).*isfinite(WGmatrixbigfine)); % both are finite
                temp4interp(becareful)=(sj(N_j)*temp4interp(becareful).^ezc8(N_j)+(1-sj(N_j))*WGmatrixbigfine(becareful).^ezc8(N_j)).^ezc6(N_j);
                temp4interp((EVinterp==0)&(WGmatrixbigfine==0))=0; % Is actually zero
            else % not using warmglow
                temp4(~(temp4==-Inf))=(sj(N_j)*temp4(~(temp4==-Inf)).^ezc8(N_j)).^ezc6(N_j);
                temp4(EV==0)=0;
                temp4interp(~(temp4interp==-Inf))=(sj(N_j)*temp4interp(~(temp4interp==-Inf)).^ezc8(N_j)).^ezc6(N_j);
                temp4interp(EVinterp==0)=0;
            end

            % Refine d2 out of the continuation (ezc9 handles the sign so the max is correct), coarse and fine
            temp4_onlyd3=max(ezc9*ezc3*reshape((~isinf(temp4)).*temp4,[N_d2,N_d3*N_a1,N_bothz]),[],1);
            [temp4interp_onlyd3,d2indexfine]=max(ezc9*ezc3*reshape((~isinf(temp4interp)).*temp4interp,[N_d2,N_d3*N_a1prime,N_bothz]),[],1);
            d2indexfine_resh=reshape(d2indexfine,[N_d3,N_a1prime,N_bothz]);

            % DiscountedEV (the ezc9 outside undoes the sign flip used inside the refine)
            DiscountedEV=DiscountFactorParamsVec*ezc9*reshape(temp4_onlyd3,[N_d3,N_a1,1,1,N_bothz]);
            DiscountedEVinterp=DiscountFactorParamsVec*ezc9*reshape(temp4interp_onlyd3,[N_d3,N_a1prime,1,1,N_bothz]);

            for z_c=1:N_bothz
                z_val=bothz_gridvals(z_c,:);
                DiscountedEV_z=DiscountedEV(:,:,:,:,z_c);
                DiscountedEV_z_d13=repelem(DiscountedEV_z,N_d1,1);
                DiscountedEVinterp_z=DiscountedEVinterp(:,:,:,:,z_c);
                DiscountedEVinterp_z_d13=repelem(DiscountedEVinterp_z,N_d1,1);
                d2indexfine_resh_z=d2indexfine_resh(:,:,z_c);
                for e_c=1:N_e
                    e_val=e_gridvals(e_c,:);
                    ReturnMatrix_ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,special_n_bothz,special_n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0);
                    % Modify the Return Function appropriately for Epstein-Zin Preferences
                    becareful=isfinite(ReturnMatrix_ze); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    temp2=ReturnMatrix_ze;
                    temp2(becareful)=ReturnMatrix_ze(becareful).^ezc2(N_j);
                    entireRHS_ze=ezc1*temp2+DiscountedEV_z_d13;
                    entireRHS_ze(isnan(entireRHS_ze))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                    temp5=~(entireRHS_ze==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                    entireRHS_ze(temp5)=entireRHS_ze(temp5).^ezc7(N_j);  % matlab otherwise puts 0 to negative power to infinity
                    [~,maxindex]=max(entireRHS_ze,[],2);

                    midpoint=max(min(maxindex,n_a1(1)-1),2);
                    a1primeindexesfine=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,special_n_bothz,special_n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, z_val, e_val, ReturnFnParamsCell,2,0);
                    becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    temp2_ii=ReturnMatrix_ii;
                    temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(N_j);
                    da1prime=(1:1:N_d13)'+N_d13*(a1primeindexesfine-1);
                    entireRHS_ii=ezc1*temp2_ii+reshape(DiscountedEVinterp_z_d13(da1prime(:)),[N_d13*n2long,N_a1*N_a2]);
                    entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                    temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                    entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(N_j);
                    [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                    V_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(Vtempii,1);
                    d_ind=rem(maxindexL2-1,N_d13)+1;
                    allind=d_ind+N_d13*aind;
                    mid_at=midpoint(allind);
                    L2offset=ceil(maxindexL2/N_d13);
                    linidx_lower  = d_ind                    + N_d13*n2long*aind;
                    linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind;
                    isInfLower    = (temp2_ii(linidx_lower) == -Inf);
                    isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
                    inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                    inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                    flag_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

                    Policy_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
                    % d2 lookup — read off the FINE refine at the chosen fine a1prime point
                    d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1;
                    a1mid=midpoint(allind);
                    a1fine=(a1mid+(a1mid-1)*n2short)+L2offset-n2short-2; % chosen fine a1prime index
                    linlookup=d3opt+N_d3*(a1fine-1);
                    d2index_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(d2indexfine_resh_z(linlookup),1);
                end
            end
        end
    end

    % combine across d4 (inlined)
    [Vbest,d4winner]=max(V_ford4_jj,[],4);
    V(:,:,:,N_j)=Vbest;
    Ncomb=N_a*N_bothz*N_e;
    linidx=(1:1:Ncomb)'+Ncomb*(reshape(d4winner,[Ncomb,1])-1);
    polenc=reshape(Policy_ford4_jj(linidx),[N_a,N_bothz,N_e]);
    d2winner=reshape(d2index_ford4_jj(linidx),[N_a,N_bothz,N_e]);
    flagwinner=reshape(flag_ford4_jj(linidx),[N_a,N_bothz,N_e]);
    d13part=rem(polenc-1,N_d13)+1;
    tmp=ceil(polenc/N_d13);
    midpart=rem(tmp-1,N_a1)+1;
    L2offset=ceil(tmp/N_a1);
    adjust=(L2offset<1+n2short+1);
    a1prime_low=midpart-adjust;
    L2ind=L2offset-(n2short+1)*(~adjust);
    d1part=rem(d13part-1,N_d1)+1;
    d3part=rem(ceil(d13part/N_d1)-1,N_d3)+1;
    Policy(1,:,:,:,N_j)=reshape(d1part,[1,N_a,N_bothz,N_e]);
    Policy(2,:,:,:,N_j)=reshape(d2winner,[1,N_a,N_bothz,N_e]);
    Policy(3,:,:,:,N_j)=reshape(d3part,[1,N_a,N_bothz,N_e]);
    Policy(4,:,:,:,N_j)=reshape(d4winner,[1,N_a,N_bothz,N_e]);
    Policy(5,:,:,:,N_j)=reshape(a1prime_low,[1,N_a,N_bothz,N_e]);
    Policy(6,:,:,:,N_j)=reshape(L2ind,[1,N_a,N_bothz,N_e]);
    Policy(7,:,:,:,N_j)=reshape(flagwinner,[1,N_a,N_bothz,N_e]);
end


%% Iterate backwards
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);
    if vfoptions.EZoneminusbeta==1
        ezc1=1-DiscountFactorParamsVec; % Just in case it depends on age
    elseif vfoptions.EZoneminusbeta==2
        ezc1=1-sj(jj)*DiscountFactorParamsVec;
    end

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [a2primeIndex,a2primeProbs]=CreateRiskyAssetFnMatrix(aprimeFn, n_d23, n_a2, n_u, d23_grid, a2_grid, u_grid, aprimeFnParamsVec,2);

    % If there is a warm-glow, evaluate the warmglowfn
    if warmglow==1
        WGParamsVec=CreateVectorFromParams(Parameters, vfoptions.WarmGlowBequestsFnParamsNames,jj);
        WGmatrixraw=CreateWarmGlowFnMatrix_Case1_Disc_Par2(vfoptions.WarmGlowBequestsFn, n_a2, a2_grid, WGParamsVec);
        WGmatrix=WGmatrixraw;
        WGmatrix(isfinite(WGmatrixraw))=(ezc4*WGmatrixraw(isfinite(WGmatrixraw))).^ezc5(jj);
        WGmatrix(WGmatrixraw==0)=0; % otherwise zero to negative power is set to infinity
        WGmatrix(WGmatrixraw==-Inf)=-Inf*ezc4; % a -Inf (dead) continuation must stay infinitely bad: with ezc4=-1 the untouched -Inf would come out of ezc3*beta*(.) as +Inf
        % Switch WGmatrix from being in terms of a2prime to being in terms of d23 (in expectation because of the u shocks)
        skipinterpWG=logical(WGmatrix(a2primeIndex)==WGmatrix(a2primeIndex+1));
        aprimeProbsWG=a2primeProbs; % [N_d23,N_u]
        aprimeProbsWG(skipinterpWG)=0;
        WG1=WGmatrix(a2primeIndex).*aprimeProbsWG; % probability of lower grid point
        WG2=WGmatrix(a2primeIndex+1).*(1-aprimeProbsWG); % probability of upper grid point
        WG1(isnan(WG1))=0;
        WG2(isnan(WG2))=0;
        WGmatrix=sum((WG1.*pi_u'),2)+sum((WG2.*pi_u'),2); % [N_d23,1]
    end

    EVpre=V(:,:,:,jj+1);

    % Part of Epstein-Zin is before taking expectation
    temp=EVpre;
    temp(isfinite(EVpre))=(ezc4*EVpre(isfinite(EVpre))).^ezc5(jj);
    temp(EVpre==-Inf)=-Inf*ezc4; % a -Inf (dead) continuation must stay infinitely bad: with ezc4=-1 the untouched -Inf would come out of ezc3*beta*(.) as +Inf

    % Expectation over eprime (on the transformed object)
    EVnext=sum(temp.*shiftdim(pi_e_J(:,jj+1),-2),3); % [N_a,N_bothz]

    if isstruct(pi_semiz_J)
        pi_semiz=gpuArray(reshape(full(pi_semiz_J.(['j',num2str(jj)])),[N_semiz,N_semiz,N_d4]));
    else
        pi_semiz=pi_semiz_J(:,:,:,jj);
    end

    bothz_gridvals=bothz_gridvals_J(:,:,jj);
    e_gridvals=e_gridvals_J(:,:,jj);
    pi_z=pi_z_J(:,:,jj);

    %% per-period inner with e (inlined; e already integrated out of EVnext)
    aprimeIndex=repelem((1:1:N_a1)',N_d23,N_u)+N_a1*repmat(a2primeIndex-1,N_a1,1);
    aprimeplus1Index=repelem((1:1:N_a1)',N_d23,N_u)+N_a1*repmat(a2primeIndex,N_a1,1);

    if vfoptions.lowmemory==0
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z, pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            % Expectation over bothz' (on the transformed object)
            EVinf=(EVnext==-Inf); EVpinf=(EVnext==Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; EV(EVpinf)=1e250; EV(isnan(EV))=0; % stop +-Inf*0 -> NaN inside the product; a NaN entry contributes zero, as in the broadcast
            EV=EV*pi_bothz';
            EVinf=(EVinf*(pi_bothz'>0)>0); EVpinf=(EVpinf*(pi_bothz'>0)>0);
            EV(EVinf)=-Inf; EV(EVpinf)=Inf; EV(EVinf&EVpinf)=NaN; % exact +-Inf restoration; Inf-Inf is NaN, as in the broadcast sum
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            % u-lottery on the transformed object
            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u',2)+sum(EV2.*pi_u',2);
            EV=reshape(EV,[N_d23,N_a1,N_bothz]);

            % Interpolate the transformed EV over a1prime (BEFORE the certainty-equivalent power ^ezc6)
            EVinterp=permute(interp1(a1_gridvals,permute(EV,[2,1,3]),a1prime_grid),[2,1,3]); % [N_d23,N_a1prime,N_bothz]

            % Certainty-equivalent (and mortality-risk/warm-glow) transform, pointwise
            temp4=EV;
            temp4interp=EVinterp;
            if warmglow==1
                WGmatrixbig=WGmatrix.*ones(1,N_a1,N_bothz);
                becareful=logical((~(temp4==-Inf)).*isfinite(WGmatrixbig)); % both are finite
                temp4(becareful)=(sj(jj)*temp4(becareful).^ezc8(jj)+(1-sj(jj))*WGmatrixbig(becareful).^ezc8(jj)).^ezc6(jj);
                temp4((EV==0)&(WGmatrixbig==0))=0; % Is actually zero
                WGmatrixbigfine=WGmatrix.*ones(1,N_a1prime,N_bothz);
                becareful=logical((~(temp4interp==-Inf)).*isfinite(WGmatrixbigfine)); % both are finite
                temp4interp(becareful)=(sj(jj)*temp4interp(becareful).^ezc8(jj)+(1-sj(jj))*WGmatrixbigfine(becareful).^ezc8(jj)).^ezc6(jj);
                temp4interp((EVinterp==0)&(WGmatrixbigfine==0))=0; % Is actually zero
            else % not using warmglow
                temp4(~(temp4==-Inf))=(sj(jj)*temp4(~(temp4==-Inf)).^ezc8(jj)).^ezc6(jj);
                temp4(EV==0)=0;
                temp4interp(~(temp4interp==-Inf))=(sj(jj)*temp4interp(~(temp4interp==-Inf)).^ezc8(jj)).^ezc6(jj);
                temp4interp(EVinterp==0)=0;
            end

            % Refine d2 out of the continuation (ezc9 handles the sign so the max is correct), coarse and fine
            temp4_onlyd3=max(ezc9*ezc3*reshape((~isinf(temp4)).*temp4,[N_d2,N_d3*N_a1,N_bothz]),[],1);
            [temp4interp_onlyd3,d2indexfine]=max(ezc9*ezc3*reshape((~isinf(temp4interp)).*temp4interp,[N_d2,N_d3*N_a1prime,N_bothz]),[],1);
            d2indexfine_resh=reshape(d2indexfine,[N_d3,N_a1prime,N_bothz]);

            % DiscountedEV (the ezc9 outside undoes the sign flip used inside the refine)
            DiscountedEV=DiscountFactorParamsVec*ezc9*reshape(temp4_onlyd3,[N_d3,N_a1,1,1,N_bothz]);
            DiscountedEVinterp=DiscountFactorParamsVec*ezc9*reshape(temp4interp_onlyd3,[N_d3,N_a1prime,1,1,N_bothz]);
            DiscountedEV_d13=repelem(DiscountedEV,N_d1,1);
            DiscountedEVinterp_d13=repelem(DiscountedEVinterp,N_d1,1);

            % Level-1 Return at coarse a1prime grid
            ReturnMatrix_d4=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,n_bothz,n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals, e_gridvals, ReturnFnParamsCell,1,0);
            % Modify the Return Function appropriately for Epstein-Zin Preferences
            becareful=isfinite(ReturnMatrix_d4); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
            temp2=ReturnMatrix_d4;
            temp2(becareful)=ReturnMatrix_d4(becareful).^ezc2(jj);
            entireRHS=ezc1*temp2+DiscountedEV_d13; % broadcast a2,e
            entireRHS(isnan(entireRHS))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
            temp5=~(entireRHS==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
            entireRHS(temp5)=entireRHS(temp5).^ezc7(jj);  % matlab otherwise puts 0 to negative power to infinity

            [~,maxindex]=max(entireRHS,[],2);

            midpoint=max(min(maxindex,n_a1(1)-1),2);
            a1primeindexesfine=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,n_bothz,n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, bothz_gridvals, e_gridvals, ReturnFnParamsCell,2,0);
            becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
            temp2_ii=ReturnMatrix_ii;
            temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(jj);
            da1primez=(1:1:N_d13)'+N_d13*(a1primeindexesfine-1)+N_d13*N_a1prime*zind;
            entireRHS_ii=ezc1*temp2_ii+reshape(DiscountedEVinterp_d13(da1primez(:)),[N_d13*n2long,N_a1*N_a2,N_bothz,N_e]);
            entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
            temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
            entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(jj);
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            V_ford4_jj(:,:,:,d4_c)=shiftdim(Vtempii,1);
            d_ind=rem(maxindexL2-1,N_d13)+1;
            allind=d_ind+N_d13*aind+N_d13*N_a*zeindB;
            mid_at=shiftdim(squeeze(midpoint(allind)),-1);
            L2offset=ceil(maxindexL2/N_d13);
            linidx_lower  = d_ind                    + N_d13*n2long*aind + N_d13*n2long*N_a*zeindB;
            linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind + N_d13*n2long*N_a*zeindB;
            isInfLower    = (temp2_ii(linidx_lower) == -Inf);
            isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
            inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
            inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
            flag_ford4_jj(:,:,:,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

            Policy_ford4_jj(:,:,:,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
            % d2 lookup — read off the FINE refine at the chosen fine a1prime point (d2indexfine_resh depends on (d3,a1prime,bothz) — not e)
            d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1; % [1,N_a,N_bothz,N_e]
            a1mid=midpoint(allind); % [1,N_a,N_bothz,N_e]
            a1fine=(a1mid+(a1mid-1)*n2short)+L2offset-n2short-2; % chosen fine a1prime index
            zlin=shiftdim(gpuArray(0:N_bothz-1),-1); % [1,1,N_bothz]
            linlookup=d3opt+N_d3*(a1fine-1)+N_d3*N_a1prime*zlin; % broadcasts to [1,N_a,N_bothz,N_e]
            d2index_ford4_jj(:,:,:,d4_c)=shiftdim(d2indexfine_resh(linlookup),1);
        end

    elseif vfoptions.lowmemory==1
        special_n_e=ones(1,length(n_e));
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z, pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            % Expectation over bothz' (on the transformed object)
            EVinf=(EVnext==-Inf); EVpinf=(EVnext==Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; EV(EVpinf)=1e250; EV(isnan(EV))=0; % stop +-Inf*0 -> NaN inside the product; a NaN entry contributes zero, as in the broadcast
            EV=EV*pi_bothz';
            EVinf=(EVinf*(pi_bothz'>0)>0); EVpinf=(EVpinf*(pi_bothz'>0)>0);
            EV(EVinf)=-Inf; EV(EVpinf)=Inf; EV(EVinf&EVpinf)=NaN; % exact +-Inf restoration; Inf-Inf is NaN, as in the broadcast sum
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            % u-lottery on the transformed object
            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u',2)+sum(EV2.*pi_u',2);
            EV=reshape(EV,[N_d23,N_a1,N_bothz]);

            % Interpolate the transformed EV over a1prime (BEFORE the certainty-equivalent power ^ezc6)
            EVinterp=permute(interp1(a1_gridvals,permute(EV,[2,1,3]),a1prime_grid),[2,1,3]); % [N_d23,N_a1prime,N_bothz]

            % Certainty-equivalent (and mortality-risk/warm-glow) transform, pointwise
            temp4=EV;
            temp4interp=EVinterp;
            if warmglow==1
                WGmatrixbig=WGmatrix.*ones(1,N_a1,N_bothz);
                becareful=logical((~(temp4==-Inf)).*isfinite(WGmatrixbig)); % both are finite
                temp4(becareful)=(sj(jj)*temp4(becareful).^ezc8(jj)+(1-sj(jj))*WGmatrixbig(becareful).^ezc8(jj)).^ezc6(jj);
                temp4((EV==0)&(WGmatrixbig==0))=0; % Is actually zero
                WGmatrixbigfine=WGmatrix.*ones(1,N_a1prime,N_bothz);
                becareful=logical((~(temp4interp==-Inf)).*isfinite(WGmatrixbigfine)); % both are finite
                temp4interp(becareful)=(sj(jj)*temp4interp(becareful).^ezc8(jj)+(1-sj(jj))*WGmatrixbigfine(becareful).^ezc8(jj)).^ezc6(jj);
                temp4interp((EVinterp==0)&(WGmatrixbigfine==0))=0; % Is actually zero
            else % not using warmglow
                temp4(~(temp4==-Inf))=(sj(jj)*temp4(~(temp4==-Inf)).^ezc8(jj)).^ezc6(jj);
                temp4(EV==0)=0;
                temp4interp(~(temp4interp==-Inf))=(sj(jj)*temp4interp(~(temp4interp==-Inf)).^ezc8(jj)).^ezc6(jj);
                temp4interp(EVinterp==0)=0;
            end

            % Refine d2 out of the continuation (ezc9 handles the sign so the max is correct), coarse and fine
            temp4_onlyd3=max(ezc9*ezc3*reshape((~isinf(temp4)).*temp4,[N_d2,N_d3*N_a1,N_bothz]),[],1);
            [temp4interp_onlyd3,d2indexfine]=max(ezc9*ezc3*reshape((~isinf(temp4interp)).*temp4interp,[N_d2,N_d3*N_a1prime,N_bothz]),[],1);
            d2indexfine_resh=reshape(d2indexfine,[N_d3,N_a1prime,N_bothz]);

            % DiscountedEV (the ezc9 outside undoes the sign flip used inside the refine)
            DiscountedEV=DiscountFactorParamsVec*ezc9*reshape(temp4_onlyd3,[N_d3,N_a1,1,1,N_bothz]);
            DiscountedEVinterp=DiscountFactorParamsVec*ezc9*reshape(temp4interp_onlyd3,[N_d3,N_a1prime,1,1,N_bothz]);
            DiscountedEV_d13=repelem(DiscountedEV,N_d1,1);
            DiscountedEVinterp_d13=repelem(DiscountedEVinterp,N_d1,1);

            for e_c=1:N_e
                e_val=e_gridvals(e_c,:);
                ReturnMatrix_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,n_bothz,special_n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals, e_val, ReturnFnParamsCell,1,0);
                % Modify the Return Function appropriately for Epstein-Zin Preferences
                becareful=isfinite(ReturnMatrix_e); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                temp2=ReturnMatrix_e;
                temp2(becareful)=ReturnMatrix_e(becareful).^ezc2(jj);
                entireRHS_e=ezc1*temp2+DiscountedEV_d13;
                entireRHS_e(isnan(entireRHS_e))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                temp5=~(entireRHS_e==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                entireRHS_e(temp5)=entireRHS_e(temp5).^ezc7(jj);  % matlab otherwise puts 0 to negative power to infinity
                [~,maxindex]=max(entireRHS_e,[],2);

                midpoint=max(min(maxindex,n_a1(1)-1),2);
                a1primeindexesfine=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,n_bothz,special_n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, bothz_gridvals, e_val, ReturnFnParamsCell,2,0);
                becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                temp2_ii=ReturnMatrix_ii;
                temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(jj);
                da1primez=(1:1:N_d13)'+N_d13*(a1primeindexesfine-1)+N_d13*N_a1prime*zind;
                entireRHS_ii=ezc1*temp2_ii+reshape(DiscountedEVinterp_d13(da1primez(:)),[N_d13*n2long,N_a1*N_a2,N_bothz]);
                entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(jj);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                V_ford4_jj(:,:,e_c,d4_c)=shiftdim(Vtempii,1);
                d_ind=rem(maxindexL2-1,N_d13)+1;
                allind=d_ind+N_d13*aind+N_d13*N_a*zindB;
                mid_at=shiftdim(squeeze(midpoint(allind)),-1);
                L2offset=ceil(maxindexL2/N_d13);
                linidx_lower  = d_ind                    + N_d13*n2long*aind + N_d13*n2long*N_a*zindB;
                linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind + N_d13*n2long*N_a*zindB;
                isInfLower    = (temp2_ii(linidx_lower) == -Inf);
                isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
                inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                flag_ford4_jj(:,:,e_c,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

                Policy_ford4_jj(:,:,e_c,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
                % d2 lookup — read off the FINE refine at the chosen fine a1prime point
                d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1; % [1,N_a,N_bothz]
                a1mid=midpoint(allind);
                a1fine=(a1mid+(a1mid-1)*n2short)+L2offset-n2short-2; % chosen fine a1prime index
                zlin=shiftdim(gpuArray(0:N_bothz-1),-1);
                linlookup=d3opt+N_d3*(a1fine-1)+N_d3*N_a1prime*zlin;
                d2index_ford4_jj(:,:,e_c,d4_c)=shiftdim(d2indexfine_resh(linlookup),1);
            end
        end

    elseif vfoptions.lowmemory==2
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z, pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            % Expectation over bothz' (on the transformed object)
            EVinf=(EVnext==-Inf); EVpinf=(EVnext==Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; EV(EVpinf)=1e250; EV(isnan(EV))=0; % stop +-Inf*0 -> NaN inside the product; a NaN entry contributes zero, as in the broadcast
            EV=EV*pi_bothz';
            EVinf=(EVinf*(pi_bothz'>0)>0); EVpinf=(EVpinf*(pi_bothz'>0)>0);
            EV(EVinf)=-Inf; EV(EVpinf)=Inf; EV(EVinf&EVpinf)=NaN; % exact +-Inf restoration; Inf-Inf is NaN, as in the broadcast sum
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            % u-lottery on the transformed object
            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u',2)+sum(EV2.*pi_u',2);
            EV=reshape(EV,[N_d23,N_a1,N_bothz]);

            % Interpolate the transformed EV over a1prime (BEFORE the certainty-equivalent power ^ezc6)
            EVinterp=permute(interp1(a1_gridvals,permute(EV,[2,1,3]),a1prime_grid),[2,1,3]); % [N_d23,N_a1prime,N_bothz]

            % Certainty-equivalent (and mortality-risk/warm-glow) transform, pointwise
            temp4=EV;
            temp4interp=EVinterp;
            if warmglow==1
                WGmatrixbig=WGmatrix.*ones(1,N_a1,N_bothz);
                becareful=logical((~(temp4==-Inf)).*isfinite(WGmatrixbig)); % both are finite
                temp4(becareful)=(sj(jj)*temp4(becareful).^ezc8(jj)+(1-sj(jj))*WGmatrixbig(becareful).^ezc8(jj)).^ezc6(jj);
                temp4((EV==0)&(WGmatrixbig==0))=0; % Is actually zero
                WGmatrixbigfine=WGmatrix.*ones(1,N_a1prime,N_bothz);
                becareful=logical((~(temp4interp==-Inf)).*isfinite(WGmatrixbigfine)); % both are finite
                temp4interp(becareful)=(sj(jj)*temp4interp(becareful).^ezc8(jj)+(1-sj(jj))*WGmatrixbigfine(becareful).^ezc8(jj)).^ezc6(jj);
                temp4interp((EVinterp==0)&(WGmatrixbigfine==0))=0; % Is actually zero
            else % not using warmglow
                temp4(~(temp4==-Inf))=(sj(jj)*temp4(~(temp4==-Inf)).^ezc8(jj)).^ezc6(jj);
                temp4(EV==0)=0;
                temp4interp(~(temp4interp==-Inf))=(sj(jj)*temp4interp(~(temp4interp==-Inf)).^ezc8(jj)).^ezc6(jj);
                temp4interp(EVinterp==0)=0;
            end

            % Refine d2 out of the continuation (ezc9 handles the sign so the max is correct), coarse and fine
            temp4_onlyd3=max(ezc9*ezc3*reshape((~isinf(temp4)).*temp4,[N_d2,N_d3*N_a1,N_bothz]),[],1);
            [temp4interp_onlyd3,d2indexfine]=max(ezc9*ezc3*reshape((~isinf(temp4interp)).*temp4interp,[N_d2,N_d3*N_a1prime,N_bothz]),[],1);
            d2indexfine_resh=reshape(d2indexfine,[N_d3,N_a1prime,N_bothz]);

            % DiscountedEV (the ezc9 outside undoes the sign flip used inside the refine)
            DiscountedEV=DiscountFactorParamsVec*ezc9*reshape(temp4_onlyd3,[N_d3,N_a1,1,1,N_bothz]);
            DiscountedEVinterp=DiscountFactorParamsVec*ezc9*reshape(temp4interp_onlyd3,[N_d3,N_a1prime,1,1,N_bothz]);

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals(semizblock,:);
                semizind=shiftdim(gpuArray(0:1:N_semiz-1),-3);
                semizBind=shiftdim(gpuArray(0:1:N_semiz-1),-1);
                DiscountedEVblock=DiscountedEV(:,:,:,:,semizblock);
                DiscountedEVblock_d13=repelem(DiscountedEVblock,N_d1,1);
                DiscountedEVinterpblock=DiscountedEVinterp(:,:,:,:,semizblock);
                DiscountedEVinterpblock_d13=repelem(DiscountedEVinterpblock,N_d1,1);
                d2indexfine_reshblock=d2indexfine_resh(:,:,semizblock);
                for e_c=1:N_e
                    e_val=e_gridvals(e_c,:);
                    ReturnMatrix_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,[n_semiz,ones(1,length(n_z))],special_n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, z_valblock, e_val, ReturnFnParamsCell,1,0);
                    % Modify the Return Function appropriately for Epstein-Zin Preferences
                    becareful=isfinite(ReturnMatrix_e); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    temp2=ReturnMatrix_e;
                    temp2(becareful)=ReturnMatrix_e(becareful).^ezc2(jj);
                    entireRHS_e=ezc1*temp2+DiscountedEVblock_d13;
                    entireRHS_e(isnan(entireRHS_e))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                    temp5=~(entireRHS_e==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                    entireRHS_e(temp5)=entireRHS_e(temp5).^ezc7(jj);  % matlab otherwise puts 0 to negative power to infinity
                    [~,maxindex]=max(entireRHS_e,[],2);

                    midpoint=max(min(maxindex,n_a1(1)-1),2);
                    a1primeindexesfine=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,[n_semiz,ones(1,length(n_z))],special_n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, z_valblock, e_val, ReturnFnParamsCell,2,0);
                    becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    temp2_ii=ReturnMatrix_ii;
                    temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(jj);
                    da1primez=(1:1:N_d13)'+N_d13*(a1primeindexesfine-1)+N_d13*N_a1prime*semizind;
                    entireRHS_ii=ezc1*temp2_ii+reshape(DiscountedEVinterpblock_d13(da1primez(:)),[N_d13*n2long,N_a1*N_a2,N_semiz]);
                    entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                    temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                    entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(jj);
                    [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                    V_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(Vtempii,1);
                    d_ind=rem(maxindexL2-1,N_d13)+1;
                    allind=d_ind+N_d13*aind+N_d13*N_a*semizBind;
                    mid_at=shiftdim(squeeze(midpoint(allind)),-1);
                    L2offset=ceil(maxindexL2/N_d13);
                    linidx_lower  = d_ind                    + N_d13*n2long*aind + N_d13*n2long*N_a*semizBind;
                    linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind + N_d13*n2long*N_a*semizBind;
                    isInfLower    = (temp2_ii(linidx_lower) == -Inf);
                    isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
                    inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                    inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                    flag_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

                    Policy_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
                    % d2 lookup — read off the FINE refine at the chosen fine a1prime point
                    d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1;
                    a1mid=midpoint(allind);
                    a1fine=(a1mid+(a1mid-1)*n2short)+L2offset-n2short-2; % chosen fine a1prime index
                    zlin=shiftdim(gpuArray(0:N_semiz-1),-1);
                    linlookup=d3opt+N_d3*(a1fine-1)+N_d3*N_a1prime*zlin;
                    d2index_ford4_jj(:,semizblock,e_c,d4_c)=shiftdim(d2indexfine_reshblock(linlookup),1);
                end
            end
        end

    elseif vfoptions.lowmemory==3
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z, pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            % Expectation over bothz' (on the transformed object)
            EVinf=(EVnext==-Inf); EVpinf=(EVnext==Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; EV(EVpinf)=1e250; EV(isnan(EV))=0; % stop +-Inf*0 -> NaN inside the product; a NaN entry contributes zero, as in the broadcast
            EV=EV*pi_bothz';
            EVinf=(EVinf*(pi_bothz'>0)>0); EVpinf=(EVpinf*(pi_bothz'>0)>0);
            EV(EVinf)=-Inf; EV(EVpinf)=Inf; EV(EVinf&EVpinf)=NaN; % exact +-Inf restoration; Inf-Inf is NaN, as in the broadcast sum
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            % u-lottery on the transformed object
            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u',2)+sum(EV2.*pi_u',2);
            EV=reshape(EV,[N_d23,N_a1,N_bothz]);

            % Interpolate the transformed EV over a1prime (BEFORE the certainty-equivalent power ^ezc6)
            EVinterp=permute(interp1(a1_gridvals,permute(EV,[2,1,3]),a1prime_grid),[2,1,3]); % [N_d23,N_a1prime,N_bothz]

            % Certainty-equivalent (and mortality-risk/warm-glow) transform, pointwise
            temp4=EV;
            temp4interp=EVinterp;
            if warmglow==1
                WGmatrixbig=WGmatrix.*ones(1,N_a1,N_bothz);
                becareful=logical((~(temp4==-Inf)).*isfinite(WGmatrixbig)); % both are finite
                temp4(becareful)=(sj(jj)*temp4(becareful).^ezc8(jj)+(1-sj(jj))*WGmatrixbig(becareful).^ezc8(jj)).^ezc6(jj);
                temp4((EV==0)&(WGmatrixbig==0))=0; % Is actually zero
                WGmatrixbigfine=WGmatrix.*ones(1,N_a1prime,N_bothz);
                becareful=logical((~(temp4interp==-Inf)).*isfinite(WGmatrixbigfine)); % both are finite
                temp4interp(becareful)=(sj(jj)*temp4interp(becareful).^ezc8(jj)+(1-sj(jj))*WGmatrixbigfine(becareful).^ezc8(jj)).^ezc6(jj);
                temp4interp((EVinterp==0)&(WGmatrixbigfine==0))=0; % Is actually zero
            else % not using warmglow
                temp4(~(temp4==-Inf))=(sj(jj)*temp4(~(temp4==-Inf)).^ezc8(jj)).^ezc6(jj);
                temp4(EV==0)=0;
                temp4interp(~(temp4interp==-Inf))=(sj(jj)*temp4interp(~(temp4interp==-Inf)).^ezc8(jj)).^ezc6(jj);
                temp4interp(EVinterp==0)=0;
            end

            % Refine d2 out of the continuation (ezc9 handles the sign so the max is correct), coarse and fine
            temp4_onlyd3=max(ezc9*ezc3*reshape((~isinf(temp4)).*temp4,[N_d2,N_d3*N_a1,N_bothz]),[],1);
            [temp4interp_onlyd3,d2indexfine]=max(ezc9*ezc3*reshape((~isinf(temp4interp)).*temp4interp,[N_d2,N_d3*N_a1prime,N_bothz]),[],1);
            d2indexfine_resh=reshape(d2indexfine,[N_d3,N_a1prime,N_bothz]);

            % DiscountedEV (the ezc9 outside undoes the sign flip used inside the refine)
            DiscountedEV=DiscountFactorParamsVec*ezc9*reshape(temp4_onlyd3,[N_d3,N_a1,1,1,N_bothz]);
            DiscountedEVinterp=DiscountFactorParamsVec*ezc9*reshape(temp4interp_onlyd3,[N_d3,N_a1prime,1,1,N_bothz]);

            for z_c=1:N_bothz
                z_val=bothz_gridvals(z_c,:);
                DiscountedEV_z=DiscountedEV(:,:,:,:,z_c);
                DiscountedEV_z_d13=repelem(DiscountedEV_z,N_d1,1);
                DiscountedEVinterp_z=DiscountedEVinterp(:,:,:,:,z_c);
                DiscountedEVinterp_z_d13=repelem(DiscountedEVinterp_z,N_d1,1);
                d2indexfine_resh_z=d2indexfine_resh(:,:,z_c);
                for e_c=1:N_e
                    e_val=e_gridvals(e_c,:);
                    ReturnMatrix_ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a1,n_a1,n_a2,special_n_bothz,special_n_e, d13_with_d4, a1_gridvals, a1_gridvals, a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0);
                    % Modify the Return Function appropriately for Epstein-Zin Preferences
                    becareful=isfinite(ReturnMatrix_ze); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    temp2=ReturnMatrix_ze;
                    temp2(becareful)=ReturnMatrix_ze(becareful).^ezc2(jj);
                    entireRHS_ze=ezc1*temp2+DiscountedEV_z_d13;
                    entireRHS_ze(isnan(entireRHS_ze))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                    temp5=~(entireRHS_ze==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                    entireRHS_ze(temp5)=entireRHS_ze(temp5).^ezc7(jj);  % matlab otherwise puts 0 to negative power to infinity
                    [~,maxindex]=max(entireRHS_ze,[],2);

                    midpoint=max(min(maxindex,n_a1(1)-1),2);
                    a1primeindexesfine=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d3,special_n_d4],n2long,n_a1,n_a2,special_n_bothz,special_n_e, d13_with_d4, a1prime_grid(a1primeindexesfine), a1_gridvals, a2_gridvals, z_val, e_val, ReturnFnParamsCell,2,0);
                    becareful=isfinite(ReturnMatrix_ii); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
                    temp2_ii=ReturnMatrix_ii;
                    temp2_ii(becareful)=ReturnMatrix_ii(becareful).^ezc2(jj);
                    da1prime=(1:1:N_d13)'+N_d13*(a1primeindexesfine-1);
                    entireRHS_ii=ezc1*temp2_ii+reshape(DiscountedEVinterp_z_d13(da1prime(:)),[N_d13*n2long,N_a1*N_a2]);
                    entireRHS_ii(isnan(entireRHS_ii))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
                    temp5=~(entireRHS_ii==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
                    entireRHS_ii(temp5)=entireRHS_ii(temp5).^ezc7(jj);
                    [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                    V_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(Vtempii,1);
                    d_ind=rem(maxindexL2-1,N_d13)+1;
                    allind=d_ind+N_d13*aind;
                    mid_at=midpoint(allind);
                    L2offset=ceil(maxindexL2/N_d13);
                    linidx_lower  = d_ind                    + N_d13*n2long*aind;
                    linidx_upper  = d_ind + N_d13*(n2long-1) + N_d13*n2long*aind;
                    isInfLower    = (temp2_ii(linidx_lower) == -Inf);
                    isInfUpper    = (temp2_ii(linidx_upper) == -Inf);
                    inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                    inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                    flag_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

                    Policy_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(d_ind,1)+N_d13*(shiftdim(mid_at,1)-1)+N_d13*N_a1*(shiftdim(L2offset,1)-1);
                    % d2 lookup — read off the FINE refine at the chosen fine a1prime point
                    d3opt=rem(ceil(d_ind/N_d1)-1,N_d3)+1;
                    a1mid=midpoint(allind);
                    a1fine=(a1mid+(a1mid-1)*n2short)+L2offset-n2short-2; % chosen fine a1prime index
                    linlookup=d3opt+N_d3*(a1fine-1);
                    d2index_ford4_jj(:,z_c,e_c,d4_c)=shiftdim(d2indexfine_resh_z(linlookup),1);
                end
            end
        end
    end

    % combine across d4 (inlined)
    [Vbest,d4winner]=max(V_ford4_jj,[],4);
    V(:,:,:,jj)=Vbest;
    Ncomb=N_a*N_bothz*N_e;
    linidx=(1:1:Ncomb)'+Ncomb*(reshape(d4winner,[Ncomb,1])-1);
    polenc=reshape(Policy_ford4_jj(linidx),[N_a,N_bothz,N_e]);
    d2winner=reshape(d2index_ford4_jj(linidx),[N_a,N_bothz,N_e]);
    flagwinner=reshape(flag_ford4_jj(linidx),[N_a,N_bothz,N_e]);
    d13part=rem(polenc-1,N_d13)+1;
    tmp=ceil(polenc/N_d13);
    midpart=rem(tmp-1,N_a1)+1;
    L2offset=ceil(tmp/N_a1);
    adjust=(L2offset<1+n2short+1);
    a1prime_low=midpart-adjust;
    L2ind=L2offset-(n2short+1)*(~adjust);
    d1part=rem(d13part-1,N_d1)+1;
    d3part=rem(ceil(d13part/N_d1)-1,N_d3)+1;
    Policy(1,:,:,:,jj)=reshape(d1part,[1,N_a,N_bothz,N_e]);
    Policy(2,:,:,:,jj)=reshape(d2winner,[1,N_a,N_bothz,N_e]);
    Policy(3,:,:,:,jj)=reshape(d3part,[1,N_a,N_bothz,N_e]);
    Policy(4,:,:,:,jj)=reshape(d4winner,[1,N_a,N_bothz,N_e]);
    Policy(5,:,:,:,jj)=reshape(a1prime_low,[1,N_a,N_bothz,N_e]);
    Policy(6,:,:,:,jj)=reshape(L2ind,[1,N_a,N_bothz,N_e]);
    Policy(7,:,:,:,jj)=reshape(flagwinner,[1,N_a,N_bothz,N_e]);
end


end
