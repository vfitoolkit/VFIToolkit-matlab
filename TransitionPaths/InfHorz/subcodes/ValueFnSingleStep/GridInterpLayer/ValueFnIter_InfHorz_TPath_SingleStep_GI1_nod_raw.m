function [V, Policy, aprimeReferencePolicyNew]=ValueFnIter_InfHorz_TPath_SingleStep_GI1_nod_raw(Vnext,n_a,n_z, a_grid, z_gridvals, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)

N_a=prod(n_a);
N_z=prod(n_z);

%%
if vfoptions.lowmemory==1
    special_n_z=ones(1,length(n_z));
elseif vfoptions.lowmemory>=2
    error('vfoptions.lowmemory>=2 not supported for ValueFnIter_InfHorz_TPath_SingleStep_GI1_nod_raw')
end

% Grid interpolation
% vfoptions.ngridinterp=9;
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
aprime_grid=interp1(1:1:N_a,a_grid,linspace(1,N_a,N_a+(N_a-1)*n2short));
n2aprime=length(aprime_grid);

% For debugging, uncomment next two lines, with this 'aprime_grid' you
% should get exact same value fn as without interpolation (as it doesn't
% really interpolate, it just repeats points)
% aprime_grid=repelem(a_grid,1+n2short,1);
% aprime_grid=aprime_grid(1:(N_a+(N_a-1)*n2short));

Policy=zeros(3,N_a,N_z,'gpuArray');
aprimeReferencePolicyNew=zeros(1,N_a,N_z,'gpuArray'); % the third output, see where it is filled below %first dim indexes the optimal choice for aprime rest of dimensions a,z (extra channel for PolicyL2flag pilot)

%%
% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames);
DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames);
DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

if vfoptions.lowmemory==0

    EV=Vnext;
    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=EV*pi_z'; % expectation over zprime as a matrix product
    EV(EVinf*(pi_z'>0)>0)=-Inf; % exact -Inf restoration
    EV=reshape(EV,[size(EVinf,1),1,size(pi_z',2)]); % sum over z', leaving a singular second dimension

    % Interpolate EV over aprime_grid
    EVinterp=interp1(a_grid,EV,aprime_grid);

    ReturnMatrix=CreateReturnFnMatrix_Disc(ReturnFn, 0, n_a, n_z, [], a_grid, z_gridvals, ReturnFnParamsCell,0);

    entireRHS=ReturnMatrix+DiscountFactorParamsVec*EV;

    %Calc the max and it's index
    [~,maxindex]=max(entireRHS,[],1);

    % Turn this into the 'midpoint'
    midpoint=max(min(maxindex,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
    % midpoint is 1-by-n_a-by-n_z
    % THE THIRD OUTPUT, aprimeReferencePolicyNew, is for vfoptions.localsearch: the COARSE argmax over
    % aprime, which is the midpoint this raw already computes. Returned so that a localsearch solve takes
    % its reference from the same object whichever sweep produced it -- the restricted sweep's reference
    % is its own first layer's coarse argmax, and this is the unrestricted version of exactly that.
    % Callers taking two outputs are unaffected.
    % midpoint is clamped to [2,N_a-1] here, which is harmless for a window centre: loweredge slides.
    aprimeReferencePolicyNew=reshape(midpoint,[1,N_a,N_z]);
    aprimeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
    % aprime possibilities are n2long-by-n_a-by-n_z
    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn,n_z,aprime_grid(aprimeindexes),a_grid,z_gridvals,ReturnFnParamsCell,2);
    aprimez=aprimeindexes+n2aprime*shiftdim((0:1:N_z-1),-1);
    entireRHS_ii=ReturnMatrix_ii+DiscountFactorParamsVec*reshape(EVinterp(aprimez(:)),[n2long,N_a,N_z]);
    [V,maxindexL2]=max(entireRHS_ii,[],1);
    V=shiftdim(V,1);
    Policy(1,:,:)=shiftdim(squeeze(midpoint),-1); % midpoint
    Policy(2,:,:)=shiftdim(maxindexL2,-1); % aprimeL2ind
    % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
    aind = 0:1:N_a-1;
    zind = shiftdim(0:1:N_z-1, -1);
    linidx_lower = 1      + n2long*aind + n2long*N_a*zind;
    linidx_upper = n2long + n2long*aind + n2long*N_a*zind;
    isInfLower = (ReturnMatrix_ii(linidx_lower) == -Inf);
    isInfUpper = (ReturnMatrix_ii(linidx_upper) == -Inf);
    inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
    inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
    Policy(3,:,:) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

elseif vfoptions.lowmemory==1
    V=zeros(N_a,N_z,'gpuArray'); % preallocate

    for z_c=1:N_z
        z_val=z_gridvals(z_c,:);

        EV_z=Vnext.*shiftdim(pi_z(z_c,:)',-1);
        EV_z(isnan(EV_z))=0; % multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
        EV_z=sum(EV_z,2); % sum over z', leaving a singular second dimension

        % Interpolate EV over aprime_grid
        EVinterp_z=interp1(a_grid,EV_z,aprime_grid);

        ReturnMatrix_z=CreateReturnFnMatrix_Disc(ReturnFn, 0, n_a, special_n_z, [], a_grid, z_val, ReturnFnParamsCell,0);

        entireRHS_z=ReturnMatrix_z+DiscountFactorParamsVec*EV_z;

        % Calc the max and it's index
        [~,maxindex]=max(entireRHS_z,[],1);

        % Turn this into the 'midpoint'
        midpoint=max(min(maxindex,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
        % midpoint is 1-by-n_a
        % The third output, filled per z here. See the lowmemory==0 branch for what it is.
        aprimeReferencePolicyNew(1,:,z_c)=reshape(midpoint,[1,N_a]);
        aprimeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
        % aprime possibilities are n2long-by-n_a
        ReturnMatrix_ii_z=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn,special_n_z,aprime_grid(aprimeindexes),a_grid,z_val,ReturnFnParamsCell,2);
        entireRHS_ii_z=ReturnMatrix_ii_z+DiscountFactorParamsVec*reshape(EVinterp_z(aprimeindexes(:)),[n2long,N_a]);
        [Vtempii,maxindexL2]=max(entireRHS_ii_z,[],1);
        V(:,z_c)=shiftdim(Vtempii,1);
        Policy(1,:,z_c)=shiftdim(squeeze(midpoint),-1); % midpoint
        Policy(2,:,z_c)=shiftdim(maxindexL2,-1); % aprimeL2ind
        % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
        aind = 0:1:N_a-1;
        linidx_lower = 1      + n2long*aind;
        linidx_upper = n2long + n2long*aind;
        isInfLower = (ReturnMatrix_ii_z(linidx_lower) == -Inf);
        isInfUpper = (ReturnMatrix_ii_z(linidx_upper) == -Inf);
        inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
        inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
        Policy(3,:,z_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
    end
end

%% Currently Policy(1,:) is the midpoint, and Policy(2,:) the second layer
% (which ranges -n2short-1:1:1+n2short). It is much easier to use later if
% we switch Policy(1,:) to 'lower grid point' and then have Policy(2,:)
% counting 0:nshort+1 up from this.
adjust=(Policy(2,:,:,:)<1+n2short+1); % if second layer is choosing below midpoint
Policy(1,:,:,:)=Policy(1,:,:,:)-adjust; % lower grid point
Policy(2,:,:,:)=adjust.*Policy(2,:,:,:)+(1-adjust).*(Policy(2,:,:,:)-n2short-1); % from 1 (lower grid point) to 1+n2short+1 (upper grid point)


end
