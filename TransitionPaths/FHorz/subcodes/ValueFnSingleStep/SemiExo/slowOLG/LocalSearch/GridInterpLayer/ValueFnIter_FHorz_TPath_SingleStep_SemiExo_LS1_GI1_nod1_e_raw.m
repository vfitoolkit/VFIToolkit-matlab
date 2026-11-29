function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LS1_GI1_nod1_e_raw(V,n_d2,n_a,n_z,n_semiz, n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J,pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with a semi-exogenous state and e AND the grid interpolation layer, finite horizon,
% slowOLG, without d1 (only d2). The V input is next period value fn (across all ages), the V output is
% this period. The restricted twin of ValueFnIter_FHorz_TPath_SingleStep_SemiExo_GI1_nod1_e_raw, and
% EXACTLY ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LS1_GI1_e_raw with N_d1=1: for each d2, TWO LAYERS,
% BOTH CONDITIONAL ON d2: a coarse max over the window (whose answer IS the new reference, unclamped),
% then the interpolation layer around that argmax clamped to [loweredge+1,loweredge+2n-1]; last the max
% over d2.
%
% THE REFERENCE is a COARSE aprime index per (d2,a,bothz,e,j), [N_d2,N_a,N_bothz,N_e,N_j], bothz=(semiz,z)
% with semiz fastest, e after bothz.
%
% EV is built EXACTLY as the unrestricted raw builds it: the expectation over e is taken UP FRONT for
% every age (Vnext), then the (semiz,z) expectation per d2. EV and EVinterp do not depend on e.
% j=N_j uses EV=0 and EVinterp=0 with a zero discount factor, so R+0 is R exactly.
%
% Policy comes out in the SAME form as the unrestricted raw, (d2, lower coarse point, L2, L2flag), so the
% dispatcher's UnKron applies unchanged.

n_bothz=[n_semiz,n_z]; % These are the return function arguments

N_d2=prod(n_d2);
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);
N_e=prod(n_e);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[N_d2,N_a,N_bothz,N_e,N_j]);

% Grid interpolation
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=2*n2short+3;            % the interpolation layer's search set, exactly as in the standard GI raw
aprime_grid=interp1(1:1:N_a,a_grid,linspace(1,N_a,N_a+(N_a-1)*n2short));
n2aprime=length(aprime_grid);

Policy=zeros(4,N_a,N_bothz,N_e,N_j,'gpuArray'); % d2, lower coarse point, L2, L2flag
aprimeReferencePolicyNew=zeros(N_d2,N_a,N_bothz,N_e,N_j,'gpuArray');

%%
special_n_d2=ones(1,length(n_d2));

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

% Preallocate, per d2: the value, the midpoint, L2 and the L2 flag
V_ford2_jj=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
midstar_ford2_jj=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
L2star_ford2_jj=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
flag_ford2_jj=2*ones(N_a,N_bothz,N_e,N_d2,'gpuArray');

pi_e_J=shiftdim(pi_e_J,-2); % Move to third dimension

Vnext=sum(V.*pi_e_J,3); % Take expectations over e: Vnext(:,:,1,jj+1) is read for current age jj, so weight V at age jj+1 by pi_e_J(:,jj+1), the distribution of the e realized in period jj+1; first column is never read

%% The window, in COARSE grid points, one per (d2,a,bothz,e,j)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a-2*n); % [N_d2,N_a,N_bothz,N_e,N_j], a coarse index

%% Iterate backwards through j, starting from j=N_j
for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);

    if jj==N_j
        DiscountFactorParamsVec=0;
    else
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        EV=Vnext(:,:,1,jj+1); % e expectations already taken (from the next time-period V)
    end

    for d2_c=1:N_d2
        d2_val=d2_gridvals(d2_c,:);

        if jj==N_j
            % terminal age has no continuation in TPath
            EV_d2=zeros(N_a,1,N_bothz,'gpuArray');
            EVinterp_d2=zeros(n2aprime,1,N_bothz,'gpuArray');
        else
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj));
            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % [N_a,1,N_bothz]

            % Interpolate EV over aprime_grid
            EVinterp_d2=interp1(a_grid,EV_d2,aprime_grid); % (aprime,1,bothz)
        end

        loweredge_jd2=reshape(loweredge(d2_c,:,:,:,jj),[N_a,N_bothz,N_e]);

        %% LAYER 1: the coarse max over the window, on the COARSE EV
        coarseindexes=reshape(loweredge_jd2,[1,1,N_a,N_bothz,N_e])+(0:1:2*n); % [1,nC,N_a,N_bothz,N_e], coarse indices, a singleton (d) first
        % Level 6 takes the aprime array as given (aprime in dim 2) and returns [1,N_aprime,N_a,N_bothz,N_e]
        % (the single point d2_val in dim 1)
        ReturnMatrix1=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(coarseindexes), a_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,6);
        coarsez=coarseindexes+N_a*shiftdim((0:1:N_bothz-1),-2); % EV does not depend on e
        entireRHS1=ReturnMatrix1+DiscountFactorParamsVec*EV_d2(coarsez);
        [~,offset1]=max(entireRHS1,[],2);                              % [1,1,N_a,N_bothz,N_e]
        % COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
        coarseoffset=reshape(offset1,[N_a,N_bothz,N_e])-1;              % 0 to 2n, steps above loweredge

        % The new reference: THE LAYER 1 ANSWER per d2, taken straight, UNCLAMPED
        aprimeReferencePolicyNew(d2_c,:,:,:,jj)=reshape(loweredge_jd2+coarseoffset,[1,N_a,N_bothz,N_e]);

        %% LAYER 2: the interpolation layer, one coarse cell either side of the clamped midpoint
        midpoint=loweredge_jd2+min(max(coarseoffset,1),2*n-1);         % [N_a,N_bothz,N_e]
        aprimeindexes=reshape(midpoint+(midpoint-1)*n2short,[1,1,N_a,N_bothz,N_e])+(-n2short-1:1:1+n2short); % [1,n2long,N_a,N_bothz,N_e]
        ReturnMatrix2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, aprime_grid(aprimeindexes), a_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,6);
        aprimez=aprimeindexes+n2aprime*shiftdim((0:1:N_bothz-1),-2); % EVinterp does not depend on e
        % Discounting applied AFTER the gather, the same order the GI raw uses
        entireRHS2=ReturnMatrix2+DiscountFactorParamsVec*EVinterp_d2(aprimez);
        [Vtemp,offsetL2]=max(entireRHS2,[],2);                         % [1,1,N_a,N_bothz,N_e]
        L2star=reshape(offsetL2,[N_a,N_bothz,N_e]);                    % 1 to n2long

        V_ford2_jj(:,:,:,d2_c)=reshape(Vtemp,[N_a,N_bothz,N_e]);

        %% L2 flag
        % The standard GI raw's rule, with the two cell endpoints at window positions 1 and n2long.
        isInfLower=reshape(ReturnMatrix2(1,1,:,:,:)==-Inf,[N_a,N_bothz,N_e]);
        isInfUpper=reshape(ReturnMatrix2(1,n2long,:,:,:)==-Inf,[N_a,N_bothz,N_e]);
        inLowerStrict=(L2star>=2)         & (L2star<=n2short+1);
        inUpperStrict=(L2star>=n2short+3) & (L2star<=n2long-1);

        midstar_ford2_jj(:,:,:,d2_c)=midpoint;
        L2star_ford2_jj(:,:,:,d2_c)=L2star;
        flag_ford2_jj(:,:,:,d2_c)=2+(inLowerStrict & isInfLower)-(inUpperStrict & isInfUpper);
    end
    % Now we just max over d2, and keep the policy that corresponded to that
    [V_jj,d2star]=max(V_ford2_jj,[],4); % max over d2
    V(:,:,:,jj)=V_jj;
    d2lin=(1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(reshape(d2star,[N_a*N_bothz*N_e,1])-1);
    L2star=reshape(L2star_ford2_jj(d2lin),[N_a,N_bothz,N_e]);
    midstar=reshape(midstar_ford2_jj(d2lin),[N_a,N_bothz,N_e]);

    %% Policy, re-spelled from (midpoint, offset within n2long) to (lower coarse point, L2)
    % The standard GI raw's lines. L2 ends up in [1,n2short+2].
    adjust=(L2star<1+n2short+1);
    Policy(1,:,:,:,jj)=reshape(d2star,[1,N_a,N_bothz,N_e]); % d2
    Policy(2,:,:,:,jj)=reshape(midstar-adjust,[1,N_a,N_bothz,N_e]); % lower coarse point
    Policy(3,:,:,:,jj)=reshape(adjust.*L2star+(1-adjust).*(L2star-n2short-1),[1,N_a,N_bothz,N_e]); % L2
    Policy(4,:,:,:,jj)=reshape(flag_ford2_jj(d2lin),[1,N_a,N_bothz,N_e]); % L2flag
end

% NOTE ON THE ENCODING, inherited from the standard GI raw: the window's top fine point can come out as
% either (loweredge+2n, 1) or (loweredge+2n-1, n2short+2). Anything comparing these raws must use the
% DECODED fine point (1+n2short)*(P1-1)+L2 and never the raw channels.

end
