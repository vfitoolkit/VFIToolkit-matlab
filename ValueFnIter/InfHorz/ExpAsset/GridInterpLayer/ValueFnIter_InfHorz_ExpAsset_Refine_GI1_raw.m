function [V, Policy]=ValueFnIter_InfHorz_ExpAsset_Refine_GI1_raw(V0,n_d1,n_d2,n_a1,n_a2,n_z, d1_gridvals, d2_grid, a1_gridvals, a2_grid, z_gridvals, pi_z, ReturnFn, aprimeFn, Parameters, DiscountFactorParamsVec, ReturnFnParamsCell, aprimeFnParamNames, vfoptions)

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a=N_a1*N_a2;
N_z=prod(n_z);

d2_gridvals=CreateGridvals(n_d2,d2_grid,1);
d_gridvals=[repmat(d1_gridvals,N_d2,1),repelem(d2_gridvals,N_d1,1)];
a2_gridvals=CreateGridvals(n_a2,a2_grid,1);

% Grid interpolation
% vfoptions.ngridinterp=9;
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
a1prime_grid=interp1(1:1:n_a(1),a1_grid,linspace(1,n_a(1),n_a(1)+(n_a(1)-1)*n2short));
n_a1prime=length(aprime_grid);
N_a1prime=prod(n_a1prime);

a1prime_gridvals=CreateGridVals(n_a1prime,a1prime_grid,1);

%% Refine the ReturnMatrix (removing the d1 dimension)
% Since the return function is independent of time creating it once and
% then using it every iteration is good for speed, but it does use a
% lot of memory.

if vfoptions.lowmemory==0
    ReturnMatrixfine=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, n_d1,n_d2, n_a1prime, n_a1,n_a2,n_z, d_gridvals, a1prime_gridvals, a1_gridvals, a2_gridvals,z_gridvals, ReturnFnParamsCell,0,1); % Level=0, Refine=1

    % For refinement, now we solve for d*(aprime,a,z) that maximizes the ReturnFn
    [ReturnMatrixfine,dstar]=max(ReturnMatrixfine,[],1);
    ReturnMatrixfine=shiftdim(ReturnMatrixfine,1);
elseif vfoptions.lowmemory==1 % loop over z
    %% Refinement: calculate ReturnMatrix and 'remove' the d dimension
    ReturnMatrixfine=zeros(N_d2*N_a1prime,N_a,N_z,'gpuArray'); % 'refined' return matrix
    dstar=zeros(N_d2*N_a1prime,N_a,N_z,'gpuArray');
    l_z=length(n_z);
    special_n_z=ones(1,l_z,'gpuArray');
    for z_c=1:N_z
        zvals=z_gridvals(z_c,:);
        ReturnMatrix_z=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, n_d1,n_d2, n_a1prime, n_a1,n_a2,special_n_z, d_gridvals, a1prime_gridvals, a1_gridvals, a2_gridvals,zvals, ReturnFnParamsCell,0,1); % Level=0, Refine=1
        [ReturnMatrix_z,dstar_z]=max(ReturnMatrix_z,[],1); % solve for dstar
        ReturnMatrixfine(:,:,z_c)=shiftdim(ReturnMatrix_z,1);
        dstar(:,:,z_c)=shiftdim(dstar_z,1);
    end
end

temp=(1:1:N_d2)'+N_d1*((1:vfoptions.ngridinterp+1:n_aprime)-1);
ReturnMatrix=ReturnMatrixfine(temp(:),:,:);


%%
V=reshape(V0,[N_a,N_z]);
Policy=zeros(N_a,N_z,'gpuArray'); %first dim indexes the optimal choice for d and a1prime rest of dimensions a,z

% for Howards, preallocate
Ftemp=zeros(N_a,N_z,'gpuArray');
% and we need [because of experienceasset, this is very different to usual]
aaa=repelem(pi_z,N_a,1); % pi_z in the form we need to compute expectations in Howards (a1a2z,zprime)

% precompute

% I want the print that tells you distance to have number of decimal points corresponding to vfoptions.tolerance
distvstolstr=['ValueFnIter: after %i iterations the dist is %4.',num2str(-round(log10(vfoptions.tolerance))),'f \n'];

%% Precompute some aspects of experienceasset
aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames);
[a2primeIndex,a2primeProbs]=CreateExperienceAssetFnMatrix(aprimeFn, n_d2, n_a2, d2_grid, a2_grid, aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
% Note: aprimeIndex is [N_d2,N_a2], whereas aprimeProbs is [N_d2,N_a2]

aprimeIndex=repelem((1:1:N_a1)',N_d2,N_a2)+N_a1*repmat((a2primeIndex-1),N_a1prime,1); % [N_d2*N_a1,N_a2]
aprimeplus1Index=repelem((1:1:N_a1)',N_d2,N_a2)+N_a1*repmat(a2primeIndex,N_a1prime,1); % [N_d2*N_a1,N_a2]
aprimeProbs=repmat(a2primeProbs,N_a1,1,N_z);  % [N_d2*N_a1,N_a2,N_z]

%% First, just use the rough grid without interpolation to get a decent initial guess
currdist=Inf;
tempcounter=1;
while currdist>(vfoptions.multigridswitch*vfoptions.tolerance) && tempcounter<=vfoptions.maxiter

    Vold=V;

    Vlower=reshape(Vold(aprimeIndex(:),:),[N_d2*N_a1,N_a2,N_z]);
    Vupper=reshape(Vold(aprimeplus1Index(:),:),[N_d2*N_a1,N_a2,N_z]);
    % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
    skipinterp=(Vlower==Vupper);
    aprimeProbs2=aprimeProbs; % version that I can modify with skipinterp
    aprimeProbs2(skipinterp)=0; % effectively skips interpolation

    % Switch EV from being in terms of a2prime to being in terms of d2 and a2
    EV=aprimeProbs2.*Vlower+(1-aprimeProbs2).*Vupper; % (d2,a1prime,a2,zprime)
    EV(aprimeProbs2==0)=Vupper(aprimeProbs2==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs2==1)=Vlower(aprimeProbs2==1);
    % Already applied the probabilities from interpolating onto grid

    %Calc the condl expectation term (except beta), which depends on z but not on control variables
    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=reshape(EV,[],size(pi_z',1))*pi_z'; % expectation over zprime as a matrix product, leading dims folded
    EV(reshape(EVinf,[],size(pi_z',1))*(pi_z'>0)>0)=-Inf; % exact -Inf restoration
    EV=squeeze(reshape(EV,[size(EVinf,1),size(EVinf,2),1,size(pi_z',2)])); % sum over z', leaving a singular second dimension
    % EV is over (d2&a1prime,a2,1,z)

    entireRHS=ReturnMatrix+DiscountFactorParamsVec*repelem(EV,N_d1,N_a1,1);

    %Calc the max and it's index
    [Vtemp,maxindex]=max(entireRHS,[],1);

    V=shiftdim(Vtemp,1);
    Policy=shiftdim(maxindex,1);

    %% Finish up
    % Update currdist
    Vdist=V(:)-Vold(:);
    Vdist(isnan(Vdist))=0;
    currdist=max(abs(Vdist));

    if isfinite(currdist) && currdist/vfoptions.tolerance>10 && vfoptions.maxhowards>0 % Use Howards Policy Fn Iteration Improvement

        Ftemp=reshape(ReturnMatrixfine(Policy+N_d2*N_a1*(0:1:N_a-1)'+N_d2*N_a1*N_a*(0:1:N_z-1)),[N_a*N_z,1]);
        Policy_d2ind=rem(Policy(:)-1,N_d2)+1;
        Policy_a1primeind=ceil(Policy(:)/N_d2); % size(Policy_a1primeind) is [N_a*N_z,1]

        % a2primeIndex is [N_d2,N_a2]
        temp=Policy_d2ind+N_d2*repmat(repelem((0:1:N_a2-1)',N_a1,1),N_z,1); % (d2,a2) indexes in terms of (a1,a2,z)
        a2primeind=a2primeIndex(temp); % this is the lower grid point index for a2prime in terms of (a1,a2,z)
        % combine a1prime, a2prime, and z
        aprimeind=Policy_a1primeind+N_a1*(a2primeind-1); %+N_a1*N_a2*repelem((0:1:N_z-1)',N_a1*N_a2,1);
        aprimeind=reshape(aprimeind,[N_a*N_z,1]);
        aprimeplus1ind=aprimeind+N_a1; % add one to a2prime index, which means adding N_a1*1
        aprimeProbs_Howards=reshape(a2primeProbs(temp),[N_a*N_z,1]); %  a2primeProbs is [N_d2,N_a2]

        for Howards_counter=1:vfoptions.howards
            % Note: Different from outside Howards, as optimal policy depends on z, and we also need to keep Vprime in terms of
            % zprime. So get Vlower and Vupper that depend on (a,z,zprime).

            % Take expectation over a2lower and a2upper
            Vlower=V(aprimeind(:),:); % EVlower in terms of policy (so size is a-by-z-by-zprime)
            Vupper=V(aprimeplus1ind(:),:); % EVupper in terms of policy (so size is a-by-z-by-zprime)
            % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
            skipinterp=(Vlower==Vupper);
            aprimeProbs_Howards2=aprimeProbs_Howards.*ones(1,N_z);
            aprimeProbs_Howards2(skipinterp)=0; % effectively skips interpolation

            % Switch EV from being in terms of a2prime to being in terms of d2 and a2
            EV=aprimeProbs_Howards2.*Vlower+(1-aprimeProbs_Howards2).*Vupper; % (a1prime-by-a2prime,zprime)
            EV(aprimeProbs_Howards2==0)=Vupper(aprimeProbs_Howards2==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            EV(aprimeProbs_Howards2==1)=Vlower(aprimeProbs_Howards2==1);
            % Already applied the probabilities from interpolating onto grid

            % Calc the condl expectation term (except beta), which depends on z but not on control variables
            EV=aaa.*EV;
            EV(isnan(EV))=0; % multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
            EV=squeeze(sum(EV,2)); % sum over z', leaving a singular second dimension

            V=Ftemp+DiscountFactorParamsVec*EV;
            V=reshape(V,[N_a,N_z]);
        end
    end

    if vfoptions.verbose==1
        if rem(tempcounter,10)==0 % Every 10 iterations
            fprintf(distvstolstr, tempcounter,currdist) % use enough decimal points to be able to see countdown of currdist to 0
        end
    end

    tempcounter=tempcounter+1;
end


%% Switch to the fine grid with interpolation
currdist=1;
while currdist>vfoptions.tolerance && tempcounter<=vfoptions.maxiter

    Vold=V;

    Vlower=reshape(Vold(aprimeIndex(:),:),[N_d2*N_a1,N_a2,N_z]);
    Vupper=reshape(Vold(aprimeplus1Index(:),:),[N_d2*N_a1,N_a2,N_z]);
    % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
    skipinterp=(Vlower==Vupper);
    aprimeProbs2=aprimeProbs; % version that I can modify with skipinterp
    aprimeProbs2(skipinterp)=0; % effectively skips interpolation

    % Switch EV from being in terms of a2prime to being in terms of d2 and a2
    EV=aprimeProbs2.*Vlower+(1-aprimeProbs2).*Vupper; % (d2,a1prime,a2,zprime)
    EV(aprimeProbs2==0)=Vupper(aprimeProbs2==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs2==1)=Vlower(aprimeProbs2==1);
    % Already applied the probabilities from interpolating onto grid

    %Calc the condl expectation term (except beta), which depends on z but not on control variables
    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=reshape(EV,[],size(pi_z',1))*pi_z'; % expectation over zprime as a matrix product, leading dims folded
    EV(reshape(EVinf,[],size(pi_z',1))*(pi_z'>0)>0)=-Inf; % exact -Inf restoration
    EV=squeeze(reshape(EV,[size(EVinf,1),size(EVinf,2),1,size(pi_z',2)])); % sum over z', leaving a singular second dimension
    % EV is over (d2&a1prime,a2,1,z)

    % Have to reshape, permute to get a1prime as first dimension (so can interp1, which can only be done on first dimension), then permute and reshape back
    EVinterp=reshape(permute(interp1(a1_grid,permute(reshape(EV,[N_d2,N_a1prime,N_a2*1*N_z]),[2,1,3]),a1prime_grid),[2,1,3]),[N_d2*N_a1prime,N_a2,1,N_z]);

    entireRHS=ReturnMatrixfine+DiscountFactorParamsVec*repelem(EVinterp,1,N_a1,1,1);

    %Calc the max and it's index
    [Vtemp,maxindex]=max(entireRHS,[],1);

    V=shiftdim(Vtemp,1);
    Policy=shiftdim(maxindex,1);

    %% Finish up
    % Update currdist
    Vdist=V(:)-Vold(:);
    Vdist(isnan(Vdist))=0;
    currdist=max(abs(Vdist));

    if isfinite(currdist) && currdist/vfoptions.tolerance>10 && vfoptions.maxhowards>0 % Use Howards Policy Fn Iteration Improvement

        Ftemp=reshape(ReturnMatrixfine(Policy+N_d2*N_a1prime*(0:1:N_a-1)'+N_d2*N_a1prime*N_a*(0:1:N_z-1)),[N_a*N_z,1]);
        Policy_d2ind=rem(Policy(:)-1,N_d2)+1;
        Policy_a1primeind=ceil(Policy(:)/N_d2); % size(Policy_a1primeind) is [N_a*N_z,1]

        % a2primeIndex is [N_d2,N_a2]
        temp=Policy_d2ind+N_d2*repmat(repelem((0:1:N_a2-1)',N_a1,1),N_z,1); % (d2,a2) indexes in terms of (a1,a2,z)
        a2primeind=a2primeIndex(temp); % this is the lower grid point index for a2prime in terms of (a1,a2,z)
        % combine a1prime, a2prime, and z
        aprimeind=Policy_a1primeind+N_a1prime*(a2primeind-1); %+N_a1*N_a2*repelem((0:1:N_z-1)',N_a1*N_a2,1);
        aprimeind=reshape(aprimeind,[N_a*N_z,1]);
        aprimeplus1ind=aprimeind+N_a1prime; % add one to a2prime index, which means adding N_a1prime*1
        aprimeProbs_Howards=reshape(a2primeProbs(temp),[N_a*N_z,1]); %  a2primeProbs is [N_d2,N_a2]

        for Howards_counter=1:vfoptions.howards
            % Note: Different from outside Howards, as optimal policy depends on z, and we also need to keep Vprime in terms of
            % zprime. So get Vlower and Vupper that depend on (a,z,zprime).

            % Take expectation over a2lower and a2upper
            Vlower=V(aprimeind(:),:); % EVlower in terms of policy (so size is a-by-z-by-zprime)
            Vupper=V(aprimeplus1ind(:),:); % EVupper in terms of policy (so size is a-by-z-by-zprime)
            % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
            skipinterp=(Vlower==Vupper);
            aprimeProbs_Howards2=aprimeProbs_Howards.*ones(1,N_z);
            aprimeProbs_Howards2(skipinterp)=0; % effectively skips interpolation

            % Switch EV from being in terms of a2prime to being in terms of d2 and a2
            EV=aprimeProbs_Howards2.*Vlower+(1-aprimeProbs_Howards2).*Vupper; % (a1prime-by-a2prime,zprime)
            EV(aprimeProbs_Howards2==0)=Vupper(aprimeProbs_Howards2==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            EV(aprimeProbs_Howards2==1)=Vlower(aprimeProbs_Howards2==1);
            % Already applied the probabilities from interpolating onto grid

            % Calc the condl expectation term (except beta), which depends on z but not on control variables
            EV=aaa.*EV;
            EV(isnan(EV))=0; % multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
            EV=squeeze(sum(EV,2)); % sum over z', leaving a singular second dimension

            V=Ftemp+DiscountFactorParamsVec*EV;
            V=reshape(V,[N_a,N_z]);
        end
    end

    if vfoptions.verbose==1
        if rem(tempcounter,10)==0 % Every 10 iterations
            fprintf(distvstolstr, tempcounter,currdist) % use enough decimal points to be able to see countdown of currdist to 0
        end
    end

    tempcounter=tempcounter+1;
end



%% Refine, so add d1 back into Policy
% Policy is currently
temppolicyindex=reshape(Policy,[1,N_a*N_z])+N_a1prime*gpuArray(0:1:N_a1prime*N_z-1);
Policy=reshape(dstar(temppolicyindex),[N_a,N_z]) + N_d1*(Policy-1); % Add in d1, but keep in a fully vectorized form

%% Split up the fine index into lower grid point and L2 index

end

