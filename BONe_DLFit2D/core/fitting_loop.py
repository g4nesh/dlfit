
import torch
import torch.nn.functional as F
import time
from torch.amp import autocast, GradScaler
from torchmetrics.classification import MulticlassJaccardIndex
from core import utils

def run_fitting_loop(
    model,
    device,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    num_epochs,
    config,
    metadata,
    progressbar,
    stop_event=None
):

    # Initialize Automatic Mixed Precision: detects 'cuda' vs 'cpu' before setting up GradScaler
    scaler = GradScaler(device.type)

    # Initialize the JaccardIndex metric from Torchmetrics for both training and validation
    train_metric = MulticlassJaccardIndex(
        num_classes=config['num_classes'], 
        average=None
    ).to(device)
    val_metric = MulticlassJaccardIndex(
        num_classes=config['num_classes'], 
        average=None
    ).to(device)

    # Initialize gradient accummulation
    # Actual batch size is the mini_batch_size value
    # Simulated batch size = actual batch * gradient_accumulation_steps
    gradient_accumulation_steps = 4

    # Add variables for tracking the best score and total training fitting time
    best_val_score = 0.0
    best_model_state = None
    best_epoch = -1
    total_fitting_time = 0.0
    temp_save_path = config['save_model_path'] + '_temp.pth'

    utils.log_to_console('Fitting model...')

    for epoch in range(num_epochs):
        epoch_start_time = time.time()

        # -----------------------------------------
        # Training phase
        # -----------------------------------------
        model.train()
        optimizer.zero_grad()
        total_train_loss = 0.0
        total_train_metric = torch.zeros(config['num_classes']).to(device)

        # Accommodates future implementation of additional loss functions
        if config['loss_fxn'] == 'Jaccard':
            for step, (data, target) in enumerate(train_loader):
                if stop_event and stop_event.is_set():
                    utils.log_to_console(f"[STOPPED] Exiting during training at epoch {epoch+1}")
                    return model.state_dict(), epoch, 0.0, 0, temp_save_path  # Early exit

                data = data.view(-1, *data.shape[2:]).to(device, non_blocking=True)
                target = target.view(-1, *target.shape[2:]).to(device, non_blocking=True)

                # Mixed precision (detects device type for 'cuda' or 'cpu')
                with autocast(device.type):
                    output = model(data)
                    loss = criterion(output, target)

                # Calculate the loss
                scaler.scale(loss).backward()

                # Accumulate gradients across {grad_accum_steps} mini-batch(es)
                if (step + 1) % gradient_accumulation_steps == 0 or (step + 1) == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                # Convert the output to class predictions (argmax)
                output = F.softmax(output, dim=1)
                preds = torch.argmax(output, dim=1)

                # Update loss and metric
                total_train_loss += loss.item()
                train_metric.update(preds, target)

                # Clear cache every 10 steps
                if torch.cuda.is_available() and (step + 1) % 10 == 0:
                    torch.cuda.empty_cache()
                del data, target, output

        # Compute the final training IoU score
        if config['loss_fxn'] == 'Jaccard':
            train_iou = train_metric.compute()
            total_train_metric += train_iou

        # -----------------------------------------
        # Validation phase
        # -----------------------------------------
        model.eval()
        total_val_loss = 0.0
        total_val_metric = torch.zeros(config['num_classes']).to(device)

        with torch.no_grad():
            if config['loss_fxn'] == 'Jaccard':
                for data, target in val_loader:
                    if stop_event and stop_event.is_set():
                        utils.log_to_console(f"[STOPPED] Exiting validation at epoch {epoch+1}")
                        return model.state_dict(), epoch, 0.0, 0, temp_save_path  # Early exit

                    data = data.view(-1, *data.shape[2:]).to(device, non_blocking=True)
                    target = target.view(-1, *target.shape[2:]).to(device, non_blocking=True)

                    # Calculate the validation loss
                    output = model(data)
                    loss = criterion(output, target)
                    total_val_loss += loss.item()

                    # Update metric
                    output = F.softmax(output, dim=1)
                    preds = torch.argmax(output, dim=1)
                    val_metric.update(preds, target)

                    # Clear cache every 10 steps
                    if torch.cuda.is_available() and (step + 1) % 10 == 0:
                        torch.cuda.empty_cache()
                    del data, target, output

        # Compute the final validation IoU score
        if config['loss_fxn'] == 'Jaccard':
            val_iou = val_metric.compute()
            total_val_metric += val_iou

        # Record epoch duration and total fitting time (in seconds)
        epoch_duration = time.time() - epoch_start_time
        total_fitting_time += epoch_duration

        # Print out the epoch info
        utils.log_to_console(
            f'\n'
            f'Epoch [{epoch + 1}/{num_epochs}]\n'
            f'  {len(train_loader)} iterations - epoch duration: {epoch_duration:.2f} seconds'
        )

        # Display training loss
        utils.log_to_console(f'  Training Loss: {total_train_loss / len(train_loader):.4f}')

        # Display training metric
        if config['loss_fxn'] == 'Jaccard':
            train_score = total_train_metric.mean().item()
            utils.log_to_console(f'  Training mean IoU: {train_score:.4f}')

        # Display per-class training IoU
        for class_idx in range(config['num_classes']):
            utils.log_to_console(f'  Training Class {class_idx} IoU: {train_iou[class_idx].item():.4f}')

        # Display validation loss
        utils.log_to_console(f'  Validation Loss: {total_val_loss / len(val_loader):.4f}')

        # Display validation metric
        if config['loss_fxn'] == 'Jaccard':
            val_score = total_val_metric.mean().item()
            utils.log_to_console(f'  Validation mean IoU: {val_score:.4f}')

        # Display per-class validation IoU
        for class_idx in range(config['num_classes']):
            utils.log_to_console(f'  Validation Class {class_idx} IoU: {val_iou[class_idx].item():.4f}')

        # Save model weights if validation metric improved
        if val_score > best_val_score:
            best_val_score = val_score
            # Save the model's weights and architecture
            best_model_state_dict = model.state_dict()  # Save the model weights
            best_epoch = epoch

            utils.log_to_console(
                f'A better model was found at epoch {epoch+1} with Jaccard score {best_val_score:.4f}'
            )

            # Save weights to a temp file
            torch.save({'model_state': best_model_state_dict,'metadata': metadata}, temp_save_path)

        # Reset metric for the next epoch
        train_metric.reset()
        val_metric.reset()

        # Update the learning rate at the end of the epoch
        scheduler.step()

        # Clear cache at end of epoch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Update progress bar
        progressbar['value'] += 1

    return best_model_state_dict, best_epoch, best_val_score, total_fitting_time, temp_save_path