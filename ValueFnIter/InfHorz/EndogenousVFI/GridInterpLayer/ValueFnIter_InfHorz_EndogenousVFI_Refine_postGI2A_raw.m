function [VKron,Policy]=ValueFnIter_InfHorz_EndogenousVFI_Refine_postGI2A_raw(VKron,n_d,n_a,n_z,d_gridvals,a_grid,z_gridvals,pi_z,ReturnFn,DiscountFactorParamsVec,ReturnFnParams,vfoptions)
% Endogenous VFI (Bray, 2019): identical iterations to ValueFnIter_InfHorz_Refine_postGI2A_raw, but every loop stops on the
% span over a of V-Vold within each exogenous state (tolerances apply to that span), and V is recovered in levels after
% each fine-grid loop.
% When using refinement, lowmemory is implemented in the first stage (return fn) but not the second (the actual iteration).
% Refine, so there is at least one d variable

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);

N_a1=n_a(1);
N_a2=prod(n_a(2:end));
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);
a_gridvals=CreateGridvals(n_a,a_grid,1);

n_da=[n_d,n_a];
da_gridvals=[repmat(d_gridvals,N_a,1),repelem(a_gridvals,N_d,1)];

%% CreateReturnFnMatrix_Disc_CPU creates a matrix of dimension (d and aprime)-by-a-by-z.
% Since the return function is independent of time creating it once and
% then using it every iteration is good for speed, but it does use a
% lot of memory.

if vfoptions.lowmemory==0
    ReturnMatrix=CreateReturnFnMatrix_Case2_Disc(ReturnFn,n_da, n_a, n_z, da_gridvals, a_gridvals, z_gridvals, ReturnFnParams);
    ReturnMatrix=reshape(ReturnMatrix,[N_d,N_a,N_a,N_z]);

    % For refinement, now we solve for d*(aprime,a,z) that maximizes the ReturnFn
    [ReturnMatrix,dstar]=max(ReturnMatrix,[],1);
    ReturnMatrix=shiftdim(ReturnMatrix,1);

elseif vfoptions.lowmemory==1 % loop over z
    %% Refinement: calculate ReturnMatrix and 'remove' the d dimension
    ReturnMatrix=zeros(N_a,N_a,N_z,'gpuArray'); % 'refined' return matrix
    dstar=zeros(N_a,N_a,N_z,'gpuArray');
    l_z=length(n_z);
    special_n_z=ones(1,l_z);
    for z_c=1:N_z
        zvals=z_gridvals(z_c,:);
        ReturnMatrix_z=CreateReturnFnMatrix_Case2_Disc(ReturnFn,n_da, n_a, special_n_z, da_gridvals, a_gridvals, zvals, ReturnFnParams);
        ReturnMatrix_z=reshape(ReturnMatrix_z,[N_d,N_a,N_a]);
        [ReturnMatrix_z,dstar_z]=max(ReturnMatrix_z,[],1); % solve for dstar
        ReturnMatrix(:,:,z_c)=shiftdim(ReturnMatrix_z,1);
        dstar(:,:,z_c)=shiftdim(dstar_z,1);
    end
end

%% The rest, except putting d back into Policy at the end, is all just copy-paste from ValueFnIter_InfHorz_preGI_nod_raw()
pi_z_howards=repelem(pi_z,N_a,1);

addindexforaz=gpuArray(N_a*(0:1:N_a-1)'+N_a*N_a*(0:1:N_z-1));

%%
tempcounter=1;
currdist=1;

%% First, just consider a_grid for next period
while currdist>(vfoptions.multigridswitch*vfoptions.tolerance) && tempcounter<=vfoptions.maxiter
    VKronold=VKron;

    % Calc the condl expectation term (except beta), which depends on z but not on control variables
    EV=VKronold;
    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=EV*pi_z'; % expectation over zprime as a matrix product
    EV(EVinf*(pi_z'>0)>0)=-Inf; % exact -Inf restoration
    EV=reshape(EV,[size(EVinf,1),1,size(pi_z',2)]); % sum over z', leaving a singular second dimension

    entireRHS=ReturnMatrix+DiscountFactorParamsVec*EV; % aprime by a by z

    % Calc the max and it's index
    [VKron,Policy_a]=max(entireRHS,[],1);
    VKron=shiftdim(VKron,1); % a by z

    VKrondist=reshape(VKron,[N_a,numel(VKron)/N_a])-reshape(VKronold,[N_a,numel(VKronold)/N_a]); % a-by-(exogenous states)
    currdist=max(max(VKrondist,[],1)-min(VKrondist,[],1),[],'all'); % endogenous VFI: the span over a, within each exogenous state (max and min omit the NaN from -Inf minus -Inf)

    % Use Howards Policy Fn Iteration Improvement (except for first few and last few iterations, as it is not a good idea there)
    if isfinite(currdist) && currdist/vfoptions.tolerance>10 && tempcounter<vfoptions.maxhowards
        tempmaxindex=shiftdim(Policy_a,1)+addindexforaz; % aprime index, add the index for a and z
        Ftemp=reshape(ReturnMatrix(tempmaxindex),[N_a,N_z]); % keep return function of optimal policy for using in Howards
        Policy_a=Policy_a(:); % a by z (this shape is just convenient for Howards)
        for Howards_counter=1:vfoptions.howards
            EVKrontemp=VKron(Policy_a,:);
            EVKrontemp=EVKrontemp.*pi_z_howards;
            EVKrontemp(isnan(EVKrontemp))=0;
            EVKrontemp=reshape(sum(EVKrontemp,2),[N_a,N_z]);
            VKron=Ftemp+DiscountFactorParamsVec*EVKrontemp; % interpolate EV
        end
    end

    tempcounter=tempcounter+1;

end

Policy_a=reshape(Policy_a,[1,N_a,N_z]); % Howards can mess with the size
Policy_a1=rem(Policy_a-1,N_a1)+1;
% Policy_a2=ceil(Policy/N_a1);


%% Now that we have solved on the rough grid, we resolve on the fine grid
% Based on solving a bunch of value fns with and without grid
% interpolation, the 'lower grid index' with grid interpolation is always
% within a point or two of the solution on the rough grid. So here we only
% consider +-vfoptions.maxaprimediff to set up the fine/interpolated aprime_grid

% Current optimal aprime is Policy_a
% So create an aprime_grid that is just an interpolation within +-vfoptions.maxaprimediff

% First, create an a1prime_grid that is just the +-vfoptions.maxaprimediff
% Note: this code is for models with a single endogenous state
n_a1primediff=1+2*vfoptions.maxaprimediff;
N_a1primediff=prod(n_a1primediff);
a1primeshifter=min(max(Policy_a1,1+vfoptions.maxaprimediff),N_a1-vfoptions.maxaprimediff);
a1primeindex=(-vfoptions.maxaprimediff:1:vfoptions.maxaprimediff)' +a1primeshifter; % size n_aprime-by-n_a
a1prime_grid=a1_grid(a1primeindex);
% Second, interpolate this
% Grid interpolation
% vfoptions.ngridinterp=9;
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n_a1prime=n_a1primediff+(n_a1primediff-1)*vfoptions.ngridinterp;
N_a1prime=prod(n_a1prime);
a1prime_grid=interp1((1:1:N_a1primediff)',a1prime_grid,linspace(1,N_a1primediff,N_a1primediff+(N_a1primediff-1)*vfoptions.ngridinterp)');
% Note: a1prime_grid is N_a1prime-by-N_a-by-N_z

a1prime_grid=reshape(a1prime_grid,[N_a1prime,1,N_a1,N_a2,N_z]);

EVinterpindex1=(1:1:N_a1primediff)';
EVinterpindex2=linspace(1,N_a1primediff,N_a1primediff+(N_a1primediff-1)*vfoptions.ngridinterp)';

N_aprime=N_a1prime*N_a2;
N_aprimediff=N_a1primediff*N_a2;
aprimeindex=repmat(a1primeindex,N_a2,1,1)+N_a1*repelem((0:1:N_a2-1)',N_a1primediff,1,1);

if vfoptions.lowmemory==0
    ReturnMatrixfine=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, n_z, d_gridvals, a1prime_grid,a2_grid, a1_grid,a2_grid, z_gridvals, ReturnFnParams,1,0);
    ReturnMatrixfine=reshape(ReturnMatrixfine,[N_d,N_aprime,N_a,N_z]);

    % For refinement, now we solve for d*(aprime,a,z) that maximizes the ReturnFn
    [ReturnMatrixfine,dstar]=max(ReturnMatrixfine,[],1);
    ReturnMatrixfine=shiftdim(ReturnMatrixfine,1);

elseif vfoptions.lowmemory==1 % loop over z
    % Refinement: calculate ReturnMatrix and 'remove' the d dimension
    ReturnMatrixfine=zeros(N_aprime,N_a,N_z,'gpuArray'); % 'refined' return matrix
    dstar=zeros(N_aprime,N_a,N_z,'gpuArray');
    l_z=length(n_z);
    special_n_z=ones(1,l_z);
    for z_c=1:N_z
        zvals=z_gridvals(z_c,:);
        ReturnMatrixfine_z=CreateReturnFnMatrix_Disc_DC2A(ReturnFn,n_d, special_n_z, d_gridvals, a1prime_grid(:,1,:,:,z_c),a2_grid, a1_grid,a2_grid, zvals, ReturnFnParams,1,0);
        ReturnMatrixfine_z=reshape(ReturnMatrixfine_z,[N_d,N_aprime,N_a]);
        [ReturnMatrixfine_z,dstar_z]=max(ReturnMatrixfine_z,[],1); % solve for dstar
        ReturnMatrixfine(:,:,z_c)=shiftdim(ReturnMatrixfine_z,1);
        dstar(:,:,z_c)=shiftdim(dstar_z,1);
    end
end

pi_z_alt2=shiftdim(pi_z,-2);

% For Howards we need
addindexforazfine=gpuArray(N_aprime*(0:1:N_a-1)'+N_aprime*N_a*(0:1:N_z-1));


%% Now switch to considering the fine/interpolated aprime_grid
currdist=1; % force going into the next while loop at least one iteration
tempcounter=1; % reset tempcounter
while currdist>vfoptions.tolerance && tempcounter<=vfoptions.maxiter
    VKronold=VKron;

    % Switch VKron into being over vfoptions.maxaprimediff
    EVpre=reshape(VKron(aprimeindex,:),[N_aprimediff,N_a,N_z,N_z]); % last dimension is zprime

    % Calc the condl expectation term (except beta), which depends on z but not on control variables
    EV=EVpre.*pi_z_alt2;
    EV(isnan(EV))=0; % multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
    EV=squeeze(sum(EV,4)); % sum over z', leaving a singular second dimension
    % EV is now [N_aprimediff,N_a,N_z]
    % Interpolate EV over aprime_grid

    EVinterp=reshape(interp1(EVinterpindex1,reshape(EV,[N_a1primediff,N_a2,N_a,N_z]),EVinterpindex2),[N_aprime,N_a,N_z]);

    entireRHS=ReturnMatrixfine+DiscountFactorParamsVec*EVinterp; % aprime by a by z

    % Calc the max and it's index
    [VKron,Policy_a]=max(entireRHS,[],1);
    VKron=shiftdim(VKron,1); % a by z

    VKrondist=reshape(VKron,[N_a,numel(VKron)/N_a])-reshape(VKronold,[N_a,numel(VKronold)/N_a]); % a-by-(exogenous states)
    currdist=max(max(VKrondist,[],1)-min(VKrondist,[],1),[],'all'); % endogenous VFI: the span over a, within each exogenous state (max and min omit the NaN from -Inf minus -Inf)

    % Use Howards Policy Fn Iteration Improvement (except for first few and last few iterations, as it is not a good idea there)
    if isfinite(currdist) && currdist/vfoptions.tolerance>10 && tempcounter<vfoptions.maxhowards
        tempmaxindex=shiftdim(Policy_a,1)+addindexforazfine; % aprime index, add the index for a and z, size is [N_a,N_z]
        Ftemp=reshape(ReturnMatrixfine(tempmaxindex),[N_a,N_z]); % keep return function of optimal policy for using in Howards
        % Resolve the interpolation to a (lower grid index, weight) pair once, here, instead of
        % re-interpolating the whole of EV inside every Howards step. The old version built all
        % N_aprime interpolated rows for each (a,z) and then kept one, which made Howards cost more
        % than it saved (measured as a net loss above about n_z=15 in CoreInfHorzVFIAlgoTests).
        Policy_fine1=rem(Policy_a(:)-1,N_a1prime)+1; % a1prime, in the post-GI (fine, within-window) index
        Policy_fine2=ceil(Policy_a(:)/N_a1prime); % a2prime index, on the coarse a2 grid
        Policy_L1a=ceil((Policy_fine1-1)/(n2short+1))-1;
        % as above, max(Policy_L1a,0) so the lower index and the weight agree at the window's bottom node
        Policy_lowerind=(max(Policy_L1a,0)-vfoptions.maxaprimediff+a1primeshifter(:))+N_a1*(Policy_fine2-1); % joint index over a is a1+N_a1*(a2-1), so the upper point is the next one along
        Policy_lowerprob=1- ((Policy_fine1-max(Policy_L1a,0)*(n2short+1))-1)/(n2short+1);
        lowerweightzero=(Policy_lowerprob==0); % the chosen point is a coarse node, coded as all the weight on the upper node
        upperweightzero=(Policy_lowerprob==1); % the chosen point is the window's bottom node
        for Howards_counter=1:vfoptions.howards
            EVlower=Policy_lowerprob.*VKron(Policy_lowerind,:); % [N_a*N_z,N_z], last dimension is zprime
            EVlower(lowerweightzero,:)=0; % zero weight times -Inf gives NaN, a zero weight contributes nothing
            EVupper=(1-Policy_lowerprob).*VKron(Policy_lowerind+1,:);
            EVupper(upperweightzero,:)=0;
            EVKrontemp=(EVlower+EVupper).*pi_z_howards;
            EVKrontemp(isnan(EVKrontemp))=0; % now only pi_z==0 against -Inf
            EVKrontemp=reshape(sum(EVKrontemp,2),[N_a,N_z]);
            VKron=Ftemp+DiscountFactorParamsVec*EVKrontemp;
        end
    end

    tempcounter=tempcounter+1;
end
% Endogenous VFI: recover V in levels. Once converged, VKron=T(VKronold) (the Howards step is skipped in the last
% iteration) and VKron-VKronold is a function of the exogenous states only, up to the tolerance; call it dexo (the
% mean over a of the finite entries). VKronold+c is the fixed point when c=dexo+beta*E[c'], and V=T(VKronold+c)=VKron+beta*E[c'].
% (The interpolation weights sum to one, so adding a function of the exogenous states to V adds it to the interpolated V too.)
szVKron=size(VKron);
VKrondist=reshape(VKron,[N_a,numel(VKron)/N_a])-reshape(VKronold,[N_a,numel(VKronold)/N_a]);
finitedist=isfinite(VKrondist);
VKrondist(~finitedist)=0;
dexo=sum(VKrondist,1)./max(sum(finitedist,1),1); % 1-by-(exogenous states), zero where there is no finite entry
% c solves c=dexo+beta*pi_z*c
cexo=(eye(N_z,'gpuArray')-DiscountFactorParamsVec*pi_z)\dexo'; % z-by-1
VKron=reshape(reshape(VKron,[N_a,N_z])+DiscountFactorParamsVec*(pi_z*cexo)',szVKron);



%% Do another post-GI layer
% Note: is just a copy-paste of the previous post-GI layer code
% Only difference that before we start there are two lines of code to
% convert Policy_a back into being about the nearest rough grid index
while vfoptions.postGIrepeat>0
    vfoptions.postGIrepeat=vfoptions.postGIrepeat-1;

    % Current optimal aprime is Policy_a
    % So create an aprime_grid that is just an interpolation within +-vfoptions.maxaprimediff

    % First, we switch Policy_a to be the nearest point on the rough grid
    Policy_a=reshape(Policy_a,[1,N_a,N_z]); % Howards can mess with the size
    Policy_a1=rem(Policy_a-1,N_a1prime)+1;
    % Policy_a2=ceil(Policy/N_a1prime);
    Policy_a1=ceil((Policy_a1-1)/(n2short+1))-vfoptions.maxaprimediff+a1primeshifter;
    % ceil((Policy_a1-1)/(n2short+1))-vfoptions.maxaprimediff ranges -vfoptions.maxaprimediff:1:vfoptions.maxaprimediff

    % Note: as 'postGIrepeat', we only need to do the lines of setup code that have changed.

    % First, create an a1prime_grid that is just the +-vfoptions.maxaprimediff
    % Note: this code is for models with a single endogenous state
    a1primeshifter=min(max(Policy_a1,1+vfoptions.maxaprimediff),N_a1-vfoptions.maxaprimediff);
    a1primeindex=(-vfoptions.maxaprimediff:1:vfoptions.maxaprimediff)' +a1primeshifter; % size n_aprime-by-n_a
    a1prime_grid=a1_grid(a1primeindex);
    % Second, interpolate this
    % Grid interpolation
    a1prime_grid=interp1((1:1:N_a1primediff)',a1prime_grid,linspace(1,N_a1primediff,N_a1primediff+(N_a1primediff-1)*vfoptions.ngridinterp)');
    % Note: a1prime_grid is N_a1prime-by-N_a-by-N_z

    a1prime_grid=reshape(a1prime_grid,[N_a1prime,1,N_a1,N_a2,N_z]);

    EVinterpindex1=(1:1:N_a1primediff)';
    EVinterpindex2=linspace(1,N_a1primediff,N_a1primediff+(N_a1primediff-1)*vfoptions.ngridinterp)';

    aprimeindex=repmat(a1primeindex,N_a2,1,1)+N_a1*repelem((0:1:N_a2-1)',N_a1primediff,1,1);

    if vfoptions.lowmemory==0
        ReturnMatrixfine=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, n_z, d_gridvals, a1prime_grid,a2_grid, a1_grid,a2_grid, z_gridvals, ReturnFnParams,1,0);
        ReturnMatrixfine=reshape(ReturnMatrixfine,[N_d,N_aprime,N_a,N_z]);

        % For refinement, now we solve for d*(aprime,a,z) that maximizes the ReturnFn
        [ReturnMatrixfine,dstar]=max(ReturnMatrixfine,[],1);
        ReturnMatrixfine=shiftdim(ReturnMatrixfine,1);

    elseif vfoptions.lowmemory==1 % loop over z
        % Refinement: calculate ReturnMatrix and 'remove' the d dimension
        ReturnMatrixfine=zeros(N_aprime,N_a,N_z,'gpuArray'); % 'refined' return matrix
        dstar=zeros(N_aprime,N_a,N_z,'gpuArray');
        l_z=length(n_z);
        special_n_z=ones(1,l_z);
        for z_c=1:N_z
            zvals=z_gridvals(z_c,:);
            ReturnMatrixfine_z=CreateReturnFnMatrix_Disc_DC2A(ReturnFn,n_d, special_n_z, d_gridvals, a1prime_grid(:,1,:,:,z_c),a2_grid, a1_grid,a2_grid, zvals, ReturnFnParams,1,0);
            ReturnMatrixfine_z=reshape(ReturnMatrixfine_z,[N_d,N_aprime,N_a]);
            [ReturnMatrixfine_z,dstar_z]=max(ReturnMatrixfine_z,[],1); % solve for dstar
            ReturnMatrixfine(:,:,z_c)=shiftdim(ReturnMatrixfine_z,1);
            dstar(:,:,z_c)=shiftdim(dstar_z,1);
        end
    end


    %% Now switch to considering the fine/interpolated aprime_grid
    currdist=1; % force going into the next while loop at least one iteration
    tempcounter=1; % reset tempcounter
    while currdist>vfoptions.tolerance && tempcounter<=vfoptions.maxiter
        VKronold=VKron;

        % Switch VKron into being over vfoptions.maxaprimediff
        EVpre=reshape(VKron(aprimeindex,:),[N_aprimediff,N_a,N_z,N_z]); % last dimension is zprime

        % Calc the condl expectation term (except beta), which depends on z but not on control variables
        EV=EVpre.*pi_z_alt2;
        EV(isnan(EV))=0; % multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
        EV=squeeze(sum(EV,4)); % sum over z', leaving a singular second dimension
        % EV is now [N_aprimediff,N_a,N_z]
        % Interpolate EV over aprime_grid

        EVinterp=reshape(interp1(EVinterpindex1,reshape(EV,[N_a1primediff,N_a2,N_a,N_z]),EVinterpindex2),[N_aprime,N_a,N_z]);

        entireRHS=ReturnMatrixfine+DiscountFactorParamsVec*EVinterp; % aprime by a by z

        % Calc the max and it's index
        [VKron,Policy_a]=max(entireRHS,[],1);
        VKron=shiftdim(VKron,1); % a by z

        VKrondist=reshape(VKron,[N_a,numel(VKron)/N_a])-reshape(VKronold,[N_a,numel(VKronold)/N_a]); % a-by-(exogenous states)
        currdist=max(max(VKrondist,[],1)-min(VKrondist,[],1),[],'all'); % endogenous VFI: the span over a, within each exogenous state (max and min omit the NaN from -Inf minus -Inf)

        % Use Howards Policy Fn Iteration Improvement (except for first few and last few iterations, as it is not a good idea there)
        if isfinite(currdist) && currdist/vfoptions.tolerance>10 && tempcounter<vfoptions.maxhowards
            tempmaxindex=shiftdim(Policy_a,1)+addindexforazfine; % aprime index, add the index for a and z, size is [N_a,N_z]
            Ftemp=reshape(ReturnMatrixfine(tempmaxindex),[N_a,N_z]); % keep return function of optimal policy for using in Howards
        % Resolve the interpolation to a (lower grid index, weight) pair once, here, instead of
        % re-interpolating the whole of EV inside every Howards step. The old version built all
        % N_aprime interpolated rows for each (a,z) and then kept one, which made Howards cost more
        % than it saved (measured as a net loss above about n_z=15 in CoreInfHorzVFIAlgoTests).
        Policy_fine1=rem(Policy_a(:)-1,N_a1prime)+1; % a1prime, in the post-GI (fine, within-window) index
        Policy_fine2=ceil(Policy_a(:)/N_a1prime); % a2prime index, on the coarse a2 grid
        Policy_L1a=ceil((Policy_fine1-1)/(n2short+1))-1;
        Policy_lowerind=(max(Policy_L1a,0)-vfoptions.maxaprimediff+a1primeshifter(:))+N_a1*(Policy_fine2-1); % joint index over a is a1+N_a1*(a2-1), so the upper point is the next one along
        Policy_lowerprob=1- ((Policy_fine1-max(Policy_L1a,0)*(n2short+1))-1)/(n2short+1);
        lowerweightzero=(Policy_lowerprob==0); % the chosen point is a coarse node, coded as all the weight on the upper node
        upperweightzero=(Policy_lowerprob==1); % the chosen point is the window's bottom node
        for Howards_counter=1:vfoptions.howards
            EVlower=Policy_lowerprob.*VKron(Policy_lowerind,:); % [N_a*N_z,N_z], last dimension is zprime
            EVlower(lowerweightzero,:)=0; % zero weight times -Inf gives NaN, a zero weight contributes nothing
            EVupper=(1-Policy_lowerprob).*VKron(Policy_lowerind+1,:);
            EVupper(upperweightzero,:)=0;
            EVKrontemp=(EVlower+EVupper).*pi_z_howards;
            EVKrontemp(isnan(EVKrontemp))=0; % now only pi_z==0 against -Inf
            EVKrontemp=reshape(sum(EVKrontemp,2),[N_a,N_z]);
            VKron=Ftemp+DiscountFactorParamsVec*EVKrontemp;
        end
        end

        tempcounter=tempcounter+1;
    end
    % Endogenous VFI: recover V in levels. Once converged, VKron=T(VKronold) (the Howards step is skipped in the last
    % iteration) and VKron-VKronold is a function of the exogenous states only, up to the tolerance; call it dexo (the
    % mean over a of the finite entries). VKronold+c is the fixed point when c=dexo+beta*E[c'], and V=T(VKronold+c)=VKron+beta*E[c'].
    % (The interpolation weights sum to one, so adding a function of the exogenous states to V adds it to the interpolated V too.)
    szVKron=size(VKron);
    VKrondist=reshape(VKron,[N_a,numel(VKron)/N_a])-reshape(VKronold,[N_a,numel(VKronold)/N_a]);
    finitedist=isfinite(VKrondist);
    VKrondist(~finitedist)=0;
    dexo=sum(VKrondist,1)./max(sum(finitedist,1),1); % 1-by-(exogenous states), zero where there is no finite entry
    % c solves c=dexo+beta*pi_z*c
    cexo=(eye(N_z,'gpuArray')-DiscountFactorParamsVec*pi_z)\dexo'; % z-by-1
    VKron=reshape(reshape(VKron,[N_a,N_z])+DiscountFactorParamsVec*(pi_z*cexo)',szVKron);
end

%% Switch policy to lower grid index and L2 index (is currently index on fine grid)
fineindex=reshape(Policy_a,[1,N_a,N_z]);
Policy=zeros(5,N_a,N_z,'gpuArray'); % +1 channel for PolicyL2flag
fineindexvec1=rem(fineindex-1,N_a1prime)+1; % a1prime, but in post-GI index
fineindexvec2=ceil(fineindex/N_a1prime); % a2prime index

fineindexvec1=reshape(fineindexvec1,[N_a*N_z,1]);
L1a=ceil((fineindexvec1-1)/(n2short+1))-1; % this ranges -1:0:2*vfoptions.maxaprimediff-1
% (L1a-vfoptions.maxaprimediff+1) ranges -vfoptions.maxaprimediff:1:vfoptions.maxaprimediff
% the max(L1a,0) matters only at the window's bottom node, where L1a is -1; L2 below is built off the same thing, so L1 has to be too
L1=max(L1a,0)-vfoptions.maxaprimediff+a1primeshifter(:); % lower grid point index on the full grid; the window bounds put this in 1:N_a1-1, so no clamp is needed
L1intermediate=max(L1a,0)+1; % lower grid point index (on the small grid, in form so we can get L2)
L2=fineindexvec1-(L1intermediate-1)*(n2short+1); % L2 index

Policy(2,:,:)=reshape(L1,[1,N_a,N_z]);
Policy(3,:,:)=fineindexvec2;
Policy(4,:,:)=reshape(L2,[1,N_a,N_z]);

%% For refinement, add d back into Policy
temppolicyindex=fineindex(:)+N_aprime*(0:1:N_a*N_z-1)';
Policy(1,:,:)=reshape(dstar(temppolicyindex),[N_a,N_z]); % note: dstar is defined on the fine grid

% L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
% Computed once, post-convergence. ReturnMatrixfine is [N_aprime,N_a,N_z] (after d-argmax) with aprime = a1prime_fine + N_a1prime*(a2prime-1).
fineindexvec2_flat = reshape(fineindexvec2,[N_a*N_z,1]);
aprime_lower = (L1intermediate-1)*(n2short+1) + 1 + N_a1prime*(fineindexvec2_flat-1);
aprime_upper = L1intermediate*(n2short+1)     + 1 + N_a1prime*(fineindexvec2_flat-1);
linidx_lower = aprime_lower + reshape(addindexforazfine,[N_a*N_z,1]);
linidx_upper = aprime_upper + reshape(addindexforazfine,[N_a*N_z,1]);
isInfLower = (ReturnMatrixfine(linidx_lower) == -Inf);
isInfUpper = (ReturnMatrixfine(linidx_upper) == -Inf);
inInterior = (L2 >= 2) & (L2 <= n2short+1);
Policy(5,:,:) = reshape(2 + (inInterior & isInfLower) - (inInterior & isInfUpper), [1,N_a,N_z]);

if currdist > vfoptions.tolerance
    warning(['Value fn iteration has stopped due to reaching the maximum number of iterations ', ...
             '(not due to convergence); can be set by vfoptions.maxiter. ', ...
             'Last currdist = %.16g; tolerance = %.16g.'], ...
             currdist, vfoptions.tolerance)
end

end
