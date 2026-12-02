function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_EZ_fastOLG_LS1_GI1_e_raw(V,n_d,n_a,n_z,n_e,N_j, d_gridvals, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions, sj, warmglow, ezc1,ezc2,ezc3,ezc4,ezc5,ezc6,ezc7,ezc8)
% Epstein-Zin with local search AND the grid interpolation layer, finite horizon, fastOLG (all ages at
% once), with d, z and e. fastOLG is done as (a,j,z,e): V is (a,j)-by-z-by-e.
% Two sources:
%  - the window, the two layers, the clamp, the L2 flag and the Policy re-spelling are EXACTLY those of
%    fastOLG/LocalSearch/GridInterpLayer/ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS1_GI1_e_raw (see that
%    raw): layer 1 is a coarse max over the window per d (whose answer IS the new reference, unclamped),
%    layer 2 is the interpolation layer per d around that argmax clamped to [loweredge+1,loweredge+2n-1],
%    and only then the max over d;
%  - every right-hand side is formed EXACTLY as EpsteinZin/fastOLG/GridInterpLayer/
%    ValueFnIter_FHorz_TPath_SingleStep_EZ_fastOLG_GI1_e_raw forms it: the transform (ezc4*V')^ezc5 comes
%    before BOTH expectations (over e', then over z'), with the age exponent laid along the (a,j) rows of
%    next period's V; the coarse and the fine (interpolated) discounted certainty-equivalent terms are
%    built over the whole aprime grid, age-vectorised, with the terminal age set explicitly to the
%    warm-glow term alone, then gathered on the window (layer 1, coarse) and on the fine points (layer 2);
%    the return is transformed (^ezc2) on the window only.
% Both windowed return matrices are Level 3, [N_d,window,N_a,N_j,N_z,N_e], so age is dim 4 in BOTH layers
% and the age-dependent constants are laid along dim 4 (the unrestricted raw's second layer is the folded
% Level 2, where age is dim 3: same numbers, different layout).
% When the window holds the unrestricted coarse argmax (and the clamped midpoint is the unrestricted one),
% V is bit-identical to the unrestricted EZ GI1 raw; as in the vNM LS raw, ties can name a different d.
% ONLY THE EVpre=0 PATH, which is all either source has.

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
pi_z_J=cat(1,pi_z_J,zeros(1,N_z,N_z,'gpuArray')); % append a j=N_j slot of zeros: there is no continuation value in the final period (input pi_z_J has N_j-1 slices, the transitions from periods 1..N_j-1)
N_e=prod(n_e);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[N_d,N_a,N_j,N_z,N_e]);

z_gridvals_J=shiftdim(z_gridvals_J,-3); % [1,1,1,N_j,N_z,l_z]
e_gridvals_J=reshape(e_gridvals_J,[1,1,1,N_j,1,N_e,length(n_e)]); % [1,1,1,N_j,1,N_e,l_e]

% Grid interpolation
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=2*n2short+3;            % the interpolation layer's search set, exactly as in the standard GI raw
aprime_grid=interp1(1:1:N_a,a_grid,linspace(1,N_a,N_a+(N_a-1)*n2short));
n2aprime=length(aprime_grid);

jind=shiftdim(gpuArray(0:1:N_j-1),-2);
zind=shiftdim(gpuArray(0:1:N_z-1),-3);

DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

%% The age-dependent Epstein-Zin constants, along the age dimension: dim 3 (the expectation), dim 4 (both
% layers' windowed return matrices)
ezc2_J=reshape(ezc2,[1,1,N_j]);
ezc5_J=reshape(ezc5,[1,1,N_j]);
ezc6_J=reshape(ezc6,[1,1,N_j]);
ezc7_J=reshape(ezc7,[1,1,N_j]);
ezc8_J=reshape(ezc8,[1,1,N_j]);
sj_J=reshape(sj,[1,1,N_j]);
if vfoptions.EZoneminusbeta==1
    ezc1_J=reshape(1-DiscountFactor_J,[1,1,N_j]); % (1-beta)* on this period's return, age by age
elseif vfoptions.EZoneminusbeta==2
    ezc1_J=reshape(1-sj(:).*DiscountFactor_J,[1,1,N_j]); % (1-sj*beta)* on this period's return, age by age
else
    ezc1_J=ezc1;
end
ezc1_J4=shiftdim(ezc1_J,-1); % [1,1,1,N_j] (a scalar is unchanged)
ezc2_J4=shiftdim(ezc2_J,-1);
ezc7_J4=shiftdim(ezc7_J,-1);

%% The warm-glow of bequests, exactly on the fine grid, (aprime,1,j); the coarse pass uses the strided subset
if warmglow==1
    WGmatrixfineraw=zeros(n2aprime,1,N_j,'gpuArray');
    for jj=1:N_j
        WGParamsVec=CreateVectorFromParams(Parameters, vfoptions.WarmGlowBequestsFnParamsNames,jj);
        WGmatrixfineraw(:,1,jj)=CreateWarmGlowFnMatrix_Case1_Disc_Par2(vfoptions.WarmGlowBequestsFn, n2aprime, aprime_grid, WGParamsVec);
    end
    WGfinite=isfinite(WGmatrixfineraw);
    WGmatrixfine=ezc4*WGmatrixfineraw;
    WGmatrixfine(~WGfinite)=1; % set aside, the power is for the finite entries
    WGmatrixfine=WGmatrixfine.^ezc5_J;
    WGmatrixfine(~WGfinite)=WGmatrixfineraw(~WGfinite);
    WGmatrixfine(WGmatrixfineraw==0)=0; % otherwise zero to negative power is set to infinity
    WGmatrixfine(WGmatrixfineraw==-Inf)=-Inf*ezc4; % a -Inf (dead) continuation must stay infinitely bad: with ezc4=-1 the untouched -Inf would come out of ezc3*beta*(.) as +Inf
    WGmatrix=WGmatrixfine(1:(n2short+1):end,:,:); % coarse-grid subset, (aprime,1,j)
    clear WGmatrixfineraw WGfinite
end

%% First, create the big 'next period (of transition path) expected value fn.
Vnext=V(N_a+1:end,:,:); % next period's value fn at ages 2..N_j, (a,j)-by-z-by-e: the continuation of ages 1..N_j-1
% Part of Epstein-Zin is before taking expectation
ezc5_rows=repelem(ezc5(1:N_j-1),N_a,1); % the age exponent, laid along the (a,j) rows
Vnextfinite=isfinite(Vnext);
temp=ezc4*Vnext;
temp(~Vnextfinite)=1; % set aside, the power is for the finite entries
temp=temp.^ezc5_rows;
temp(~Vnextfinite)=Vnext(~Vnextfinite);
temp(Vnext==-Inf)=-Inf*ezc4; % a -Inf (dead) continuation must stay infinitely bad: with ezc4=-1 the untouched -Inf would come out of ezc3*beta*(.) as +Inf
% Expectation over e
EVpre=[sum(temp.*pi_e_J(N_a+1:end,:,:),3); zeros(N_a,N_z,'gpuArray')]; % I use zeros in j=N_j so that can just use pi_z_J to create expectations
EVpre=reshape(EVpre,[N_a,1,N_j,N_z]);
EVinf=(EVpre==-Inf); EVpinf=(EVpre==Inf);
EV=EVpre;
EV(EVinf)=-1e250; EV(EVpinf)=1e250; EV(isnan(EV))=0; % stop +-Inf*0 -> NaN inside the product; a NaN entry contributes zero, as in the broadcast
EV=pagemtimes(permute(reshape(EV,[N_a,N_j,N_z]),[1,3,2]),permute(pi_z_J,[2,3,1])); % one matmul per age: (rows,z,j)
EVinf=(pagemtimes(permute(reshape(cast(EVinf,'like',EV),[N_a,N_j,N_z]),[1,3,2]),cast(permute(pi_z_J,[2,3,1])>0,'like',EV))>0); EVpinf=(pagemtimes(permute(reshape(cast(EVpinf,'like',EV),[N_a,N_j,N_z]),[1,3,2]),cast(permute(pi_z_J,[2,3,1])>0,'like',EV))>0);
EV(EVinf)=-Inf; EV(EVpinf)=Inf; EV(EVinf&EVpinf)=NaN; % exact +-Inf restoration; Inf-Inf is NaN, as in the broadcast sum
EV=reshape(permute(EV,[1,3,2]),[N_a,1,N_j,N_z]); % (aprime,1,j,z)
clear Vnext Vnextfinite temp EVpre ezc5_rows

% Interpolate EV over aprime_grid (BEFORE the certainty-equivalent power ^ezc6)
EVinterp=interp1(a_grid,EV,aprime_grid);

%% The certainty equivalent, age by age, on the coarse and on the fine grid
temp4=EV;
temp4interp=EVinterp;
if warmglow==1
    becareful=(~(temp4==-Inf)) & isfinite(WGmatrix); % both are finite
    temp4b=temp4;
    temp4b(~becareful)=1; % set aside
    WGb=WGmatrix;
    WGb(~isfinite(WGb))=1; % set aside
    temp4b=(sj_J.*temp4b.^ezc8_J+(1-sj_J).*WGb.^ezc8_J).^ezc6_J;
    temp4(becareful)=temp4b(becareful);
    temp4((EV==0)&(WGmatrix==0))=0; % Is actually zero
    becareful=(~(temp4interp==-Inf)) & isfinite(WGmatrixfine); % both are finite
    temp4b=temp4interp;
    temp4b(~becareful)=1; % set aside
    WGb=WGmatrixfine;
    WGb(~isfinite(WGb))=1; % set aside
    temp4b=(sj_J.*temp4b.^ezc8_J+(1-sj_J).*WGb.^ezc8_J).^ezc6_J;
    temp4interp(becareful)=temp4b(becareful);
    temp4interp((EVinterp==0)&(WGmatrixfine==0))=0; % Is actually zero
    clear temp4b WGb
else % not using warmglow
    becareful=~(temp4==-Inf);
    temp4b=temp4;
    temp4b(~becareful)=1; % set aside
    temp4b=(sj_J.*temp4b.^ezc8_J).^ezc6_J;
    temp4(becareful)=temp4b(becareful);
    temp4(EV==0)=0;
    becareful=~(temp4interp==-Inf);
    temp4b=temp4interp;
    temp4b(~becareful)=1; % set aside
    temp4b=(sj_J.*temp4b.^ezc8_J).^ezc6_J;
    temp4interp(becareful)=temp4b(becareful);
    temp4interp(EVinterp==0)=0;
    clear temp4b
end
% The terminal age has no continuation: its certainty equivalent is the warm-glow term alone, exactly the
% terminal formula of the slowOLG raw (the formula above, with its zero expectation, can differ from it:
% 0^ezc8 is Inf when ezc8<0, and sj(N_j)*Inf is NaN when sj(N_j)=0)
if warmglow==1
    WGterminal=WGmatrixfine(:,1,N_j);
    becareful=(WGterminal==0);
    WGterminal(isfinite(WGterminal))=((1-sj(N_j))*WGterminal(isfinite(WGterminal)).^ezc8(N_j)).^ezc6(N_j);
    WGterminal(becareful)=0;
    temp4interp(:,1,N_j,:)=WGterminal.*ones(1,1,1,N_z);
    temp4(:,1,N_j,:)=WGterminal(1:(n2short+1):end).*ones(1,1,1,N_z); % coarse-grid subset
else
    temp4interp(:,1,N_j,:)=0;
    temp4(:,1,N_j,:)=0;
end
clear EV EVinterp becareful

% Discounted over the whole grid and THEN gathered, as the unrestricted EZ GI1 raw; its repelem over d is
% dropped (it copies each value across d, so gathering from the un-repeated array gives the same numbers)
DiscountedEV=(ezc3*reshape(DiscountFactor_J,[1,1,N_j])).*temp4;             % [N_a,1,N_j,N_z]
DiscountedEVinterp=(ezc3*reshape(DiscountFactor_J,[1,1,N_j])).*temp4interp; % [n2aprime,1,N_j,N_z]
clear temp4 temp4interp

%% The window, in COARSE grid points, one per (d,a,j,z,e)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a-2*n); % [N_d,N_a,N_j,N_z,N_e], a coarse index

%% LAYER 1: the coarse max over the window, per d, on the COARSE discounted certainty-equivalent term
coarseindexes=reshape(loweredge,[N_d,1,N_a,N_j,N_z,N_e])+(0:1:2*n); % [N_d,2n+1,N_a,N_j,N_z,N_e], coarse indices
% Level 3 returns [N_d,N_aprime,N_a,N_j,N_z,N_e] without folding d and aprime together (aprime not shifted)
ReturnMatrix1=CreateReturnFnMatrix_fastOLG_Disc_DC1_e(ReturnFn, n_d, n_z, n_e, N_j, d_gridvals, a_grid(coarseindexes), a_grid, z_gridvals_J, e_gridvals_J, ReturnFnParamsAgeMatrix,3);

% Modify the Return Function appropriately for Epstein-Zin Preferences
becareful=isfinite(ReturnMatrix1); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
ReturnMatrixnonfinite=ReturnMatrix1(~becareful);
ReturnMatrix1(~becareful)=1; % set aside
ReturnMatrix1=ReturnMatrix1.^ezc2_J4; % age is dim 4 of the window
ReturnMatrix1(~becareful)=ReturnMatrixnonfinite;
clear ReturnMatrixnonfinite

coarsejz=coarseindexes+N_a*jind+N_a*N_j*zind; % linear index into DiscountedEV; e autofills
entireRHS1=ezc1_J4.*ReturnMatrix1+DiscountedEV(coarsejz); % [N_d,2n+1,N_a,N_j,N_z,N_e]
clear ReturnMatrix1

entireRHS1(isnan(entireRHS1))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
temp5=~(entireRHS1==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
entireRHS1(~temp5)=1; % set aside
entireRHS1=entireRHS1.^ezc7_J4;
entireRHS1(~temp5)=-Inf;

[~,offset1]=max(entireRHS1,[],2);                          % [N_d,1,N_a,N_j,N_z,N_e]
clear entireRHS1 temp5
% COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
coarseoffset=reshape(offset1,[N_d,N_a,N_j,N_z,N_e])-1;     % 0 to 2n, steps above loweredge, per d

% The new reference: THE LAYER 1 ANSWER per d, taken straight, UNCLAMPED
aprimeReferencePolicyNew=loweredge+coarseoffset;           % [N_d,N_a,N_j,N_z,N_e]

%% LAYER 2: the interpolation layer, one coarse cell either side of the clamped midpoint, per d, on the
% FINE (interpolated) discounted certainty-equivalent term
midpoint=loweredge+min(max(coarseoffset,1),2*n-1);         % [N_d,N_a,N_j,N_z,N_e]
aprimeindexes=reshape(midpoint+(midpoint-1)*n2short,[N_d,1,N_a,N_j,N_z,N_e])+(-n2short-1:1:1+n2short); % [N_d,n2long,N_a,N_j,N_z,N_e]
ReturnMatrix2=CreateReturnFnMatrix_fastOLG_Disc_DC1_e(ReturnFn, n_d, n_z, n_e, N_j, d_gridvals, aprime_grid(aprimeindexes), a_grid, z_gridvals_J, e_gridvals_J, ReturnFnParamsAgeMatrix,3);

% Modify the Return Function appropriately for Epstein-Zin Preferences (in place: -Inf stays -Inf, so
% the L2 flag below still reads the raw -Inf pattern)
becareful=isfinite(ReturnMatrix2); % a zero return is a value, not infeasible: 0^ezc2 is Inf when ezc2<0, and Inf^ezc7 is then the floor 0
ReturnMatrixnonfinite=ReturnMatrix2(~becareful);
ReturnMatrix2(~becareful)=1; % set aside
ReturnMatrix2=ReturnMatrix2.^ezc2_J4; % age is dim 4 of the window
ReturnMatrix2(~becareful)=ReturnMatrixnonfinite;
clear ReturnMatrixnonfinite becareful

aprimejz=aprimeindexes+n2aprime*jind+n2aprime*N_j*zind;    % linear index into DiscountedEVinterp; e autofills
entireRHS2=ezc1_J4.*ReturnMatrix2+DiscountedEVinterp(aprimejz); % [N_d,n2long,N_a,N_j,N_z,N_e]
entireRHS2(isnan(entireRHS2))=-Inf; % Inf-Inf (a zero return today with a dead continuation) is infeasible
temp5=~(entireRHS2==-Inf); % apply the power to everything else, +Inf included (Inf^ezc7 is the floor 0 when ezc7<0)
entireRHS2(~temp5)=1; % set aside
entireRHS2=entireRHS2.^ezc7_J4;
entireRHS2(~temp5)=-Inf;
clear temp5

[Vd,offsetL2]=max(entireRHS2,[],2);                        % [N_d,1,N_a,N_j,N_z,N_e]
L2d=reshape(offsetL2,[N_d,N_a,N_j,N_z,N_e]);               % 1 to n2long, per d

%% Then the max over d
[Vtemp,dstar]=max(Vd,[],1);                                % [1,1,N_a,N_j,N_z,N_e]
V=reshape(Vtemp,[N_a*N_j,N_z,N_e]);
dstar=reshape(dstar,[1,N_a,N_j,N_z,N_e]);

% Everything below is read AT THE CHOSEN d. Reshaped because with N_d=1 L2d and midpoint can be
% vectors and a vector indexed by a vector takes the SOURCE's orientation.
stateind=reshape(gpuArray(0:1:N_a*N_j*N_z*N_e-1),[1,N_a,N_j,N_z,N_e]);
lin=dstar+N_d*stateind;                                    % into an [N_d,N_a,N_j,N_z,N_e] array
L2star=reshape(L2d(lin),size(lin));
midstar=reshape(midpoint(lin),size(lin));

%% L2 flag, for the cell the chosen d landed in
% The standard GI raw's rule, with the two cell endpoints at window positions 1 and n2long in the
% chosen d's row of ReturnMatrix2. Computed from L2star BEFORE the re-spelling below.
base=dstar+N_d*n2long*stateind; % window position 1, at the chosen d
isInfLower=(ReturnMatrix2(base)==-Inf);
isInfUpper=(ReturnMatrix2(base+N_d*(n2long-1))==-Inf);
inLowerStrict=(L2star>=2)         & (L2star<=n2short+1);
inUpperStrict=(L2star>=n2short+3) & (L2star<=n2long-1);
L2flag=2+(inLowerStrict & isInfLower)-(inUpperStrict & isInfUpper);

%% Policy, re-spelled from (midpoint, offset within n2long) to (lower coarse point, L2)
% The standard GI raw's lines. L2 ends up in [1,n2short+2].
adjust=(L2star<1+n2short+1);
Policy=cat(1, dstar, midstar-adjust, adjust.*L2star+(1-adjust).*(L2star-n2short-1), L2flag); % [4,N_a,N_j,N_z,N_e]

% NOTE ON THE ENCODING, inherited from the standard GI raw: the window's top fine point can come out as
% either (loweredge+2n, 1) or (loweredge+2n-1, n2short+2). Anything comparing these raws must use the
% DECODED fine point (1+n2short)*(P1-1)+L2 and never the raw channels.

end
